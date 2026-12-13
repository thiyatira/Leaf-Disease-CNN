"""Grad-CAM explainability for the leaf-disease classifiers.

Works with:
  * the original Sequential CNNs (src/common.py), loaded from .keras or from the
    original weight files (--weights-only original); the last Conv2D is used.
  * flat functional transfer models (MobileNetV2 / EfficientNetB0) that take raw
    [0, 255] images; pass --layer (e.g. out_relu, top_activation) or let the script
    pick the last 4D conv-like layer.

Examples (run from the repo root):
  python src/gradcam.py --crop potato --weights-only original
  python src/gradcam.py --crop tomato --model models/tomato/mobilenetv2.keras --layer out_relu
  python src/gradcam.py --crop tomato --model original models/tomato/mobilenetv2.keras \
      models/tomato/efficientnetb0.keras            # -> results/gradcam_tomato_compare.png
  python src/gradcam.py --crop potato --weights-only original --image some_leaf.jpg
"""
import argparse
import os
import random
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

RESULTS = os.path.join(common.REPO, "results")
ORIGINAL_WEIGHTS = {
    "potato": ("models/potato/po.weights.h5", common.original_potato_cnn),
    "tomato": ("models/tomato/to.weights.h5", common.original_tomato_cnn),
}

# The original tomato notebook trained with this (non-alphabetical) class order, while
# splits/tomato.json uses sorted names. Model output j of the ORIGINAL tomato weights is
# this class; we remap it to the split's class index. Potato's original order is sorted.
ORIGINAL_TOMATO_ORDER = [
    "Tomato___Target_Spot", "Tomato___Tomato_mosaic_virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___healthy", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
]


def original_class_perm(crop):
    """perm[j] = split class index of output j for the original-notebook weights (or None)."""
    if crop != "tomato":
        return None
    classes = common.load_split(crop)["classes"]
    return [classes.index(c) for c in ORIGINAL_TOMATO_ORDER]


# Layers whose 4D output is not a useful Grad-CAM target.
_SKIP_TYPES = (
    keras.layers.InputLayer,
    keras.layers.MaxPooling2D,
    keras.layers.AveragePooling2D,
    keras.layers.Dropout,
    keras.layers.SpatialDropout2D,
    keras.layers.Rescaling,
    keras.layers.Resizing,
    keras.layers.Normalization,
    keras.layers.RandomFlip,
    keras.layers.RandomRotation,
    keras.layers.ZeroPadding2D,
    keras.layers.Cropping2D,
)


# --------------------------------------------------------------------------- model loading
def load_model(spec, crop):
    """spec: 'original' (rebuild original CNN + load original weights) or a path to
    .keras / .h5 model. Returns (model, short_name, perm) where perm maps model outputs to
    split class indices (None = identity). The original-notebook weights (po/to.*) use the
    notebook's class order; models trained by this repo use the split order."""
    if spec == "original":
        wpath, builder = ORIGINAL_WEIGHTS[crop]
        m = builder(num_classes=len(common.load_split(crop)["classes"]))
        m.load_weights(os.path.join(common.REPO, wpath))
        return m, "original_cnn", original_class_perm(crop)
    if spec.endswith(".weights.h5"):
        _, builder = ORIGINAL_WEIGHTS[crop]
        m = builder(num_classes=len(common.load_split(crop)["classes"]))
        m.load_weights(spec)
        perm = original_class_perm(crop) if os.path.basename(spec) in ("po.weights.h5", "to.weights.h5") else None
        return m, os.path.basename(spec).replace(".weights.h5", ""), perm
    try:
        m = keras.models.load_model(spec, compile=False)
    except Exception as e:  # e.g. Lambda layers need safe_mode=False (local, trusted files only)
        if "safe_mode" not in str(e) and "lambda" not in str(e).lower():
            raise
        m = keras.models.load_model(spec, compile=False, safe_mode=False)
    perm = original_class_perm(crop) if os.path.basename(spec) in ("po.keras", "to.keras") else None
    return m, os.path.splitext(os.path.basename(spec))[0], perm


def input_size(model):
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    h, w = shape[1], shape[2]
    if h is None or w is None:
        raise ValueError(f"Model {model.name} has no fixed input size: {shape}")
    return int(h), int(w)


# --------------------------------------------------------------------------- grad model
def _is_conv_like(layer):
    if isinstance(layer, (keras.Model,)) or isinstance(layer, _SKIP_TYPES):
        return False
    try:
        shape = layer.output.shape
    except (AttributeError, ValueError):
        return False
    return len(shape) == 4


def _final_logits_info(layer):
    """If the last layer applies softmax, return how to get pre-softmax logits so the
    gradient does not vanish for very confident predictions."""
    act = getattr(layer, "activation", None)
    if isinstance(layer, keras.layers.Dense) and act is keras.activations.softmax:
        return "dense"
    if isinstance(layer, keras.layers.Activation) and act is keras.activations.softmax:
        return "activation"
    if isinstance(layer, keras.layers.Softmax):
        return "activation"
    return None


class GradCAM:
    """Grad-CAM for a Keras 3 classifier that outputs class probabilities."""

    def __init__(self, model, layer_name=None, perm=None):
        self.model = model
        self.perm = perm
        self.size = input_size(model)
        final = model.layers[-1]
        self.logit_mode = _final_logits_info(final)

        if isinstance(model, keras.Sequential):
            self._build_from_sequential(layer_name)
        else:
            self._build_from_functional(layer_name)

    # Keras 3 Sequential models do not reliably expose intermediate `.output`
    # tensors, so re-trace the layers on a fresh Input to get a functional graph.
    def _build_from_sequential(self, layer_name):
        layers = self.model.layers
        if layer_name is None:
            convs = [l for l in layers if isinstance(l, keras.layers.Conv2D)]
            if not convs:
                raise ValueError("No Conv2D layer found in Sequential model")
            layer_name = convs[-1].name
        names = [l.name for l in layers]
        if layer_name not in names:
            raise ValueError(f"Layer '{layer_name}' not in model. Layers: {names}")
        inp = keras.Input(shape=(*self.size, 3))
        x, target, pre_final = inp, None, None
        for i, layer in enumerate(layers):
            if i == len(layers) - 1:
                pre_final = x
            x = layer(x, training=False)
            if layer.name == layer_name:
                target = x
        head = pre_final if self.logit_mode else x
        self.layer_name = layer_name
        self.grad_model = keras.Model(inp, [target, head])

    def _build_from_functional(self, layer_name):
        if layer_name is None:
            cands = [l for l in self.model.layers if _is_conv_like(l)]
            if not cands:
                nested = [l.name for l in self.model.layers if isinstance(l, keras.Model)]
                raise ValueError(
                    "No 4D conv-like layer at the top level of the model"
                    + (f" (nested sub-models: {nested}; flatten the model)" if nested else "")
                )
            layer_name = cands[-1].name
        target = self.model.get_layer(layer_name).output
        final = self.model.layers[-1]
        head = final.input if self.logit_mode else self.model.output
        if isinstance(head, list):
            head = head[0]
        self.layer_name = layer_name
        self.grad_model = keras.Model(self.model.inputs, [target, head])

    def _logits(self, head):
        if self.logit_mode == "dense":
            final = self.model.layers[-1]
            z = tf.matmul(head, final.kernel)
            if final.use_bias:
                z = z + final.bias
            return z
        return head  # 'activation' -> head already is the logits; None -> probabilities

    def compute(self, image, class_index=None):
        """image: HxWx3 float32 in [0, 255] at the model's input size.
        class_index is in the model's own output order. Returns (heatmap HxW in [0, 1] at
        conv resolution, probs, class_index), with probs/class_index in split order."""
        x = tf.convert_to_tensor(image[None].astype("float32"))
        with tf.GradientTape() as tape:
            conv_out, head = self.grad_model(x, training=False)
            logits = self._logits(head)
            if class_index is None:
                class_index = int(tf.argmax(logits[0]))
            score = logits[:, class_index]
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2))  # (1, C)
        cam = tf.nn.relu(tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1))[0]
        cam = cam.numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        probs = tf.nn.softmax(logits[0]).numpy() if self.logit_mode else logits[0].numpy()
        if self.perm is not None:  # report in split class order
            reordered = np.zeros_like(probs)
            reordered[self.perm] = probs
            probs, class_index = reordered, self.perm[class_index]
        return cam, probs, class_index


# --------------------------------------------------------------------------- images
def read_image(path):
    """Full-resolution RGB uint8."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return img.numpy()


def resize_for(img, size):
    """Same resize as common.make_dataset (bilinear, float32 [0, 255])."""
    return tf.image.resize(img, size).numpy().astype("float32")


def overlay(img_uint8, cam, alpha=0.4):
    h, w = img_uint8.shape[:2]
    cam_r = cv2.resize(cam.astype("float32"), (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip((1 - alpha) * img_uint8 + alpha * heat, 0, 255))


def short(cls):
    return cls.split("___", 1)[-1].replace("_", " ")


def pick_test_images(crop, per_class=2, seed=42):
    split = common.load_split(crop)
    rng = random.Random(seed)
    by_cls = {}
    for rel, lab in split["test"]:
        by_cls.setdefault(lab, []).append(rel)
    picks = []
    for lab in sorted(by_cls):
        for rel in rng.sample(by_cls[lab], min(per_class, len(by_cls[lab]))):
            picks.append((os.path.join(common.DATA_ROOT, rel), lab))
    return picks, split["classes"]


# --------------------------------------------------------------------------- figures
def explain(cam_obj, img_full):
    x = resize_for(img_full, cam_obj.size)
    cam, probs, idx = cam_obj.compute(x)
    disp = np.uint8(np.clip(x, 0, 255))
    return disp, overlay(disp, cam), cam, probs, idx


def grid_figure(cam_obj, model_name, samples, classes, out_path):
    """samples: list of (path, true_label or None). One (original | overlay) pair per sample;
    pairs wrap into two side-by-side columns when there are many samples."""
    n = len(samples)
    pairs_per_row = 1 if n <= 6 else 2
    rows = (n + pairs_per_row - 1) // pairs_per_row
    fig, axes = plt.subplots(rows, 2 * pairs_per_row, figsize=(3.3 * 2 * pairs_per_row, 3.4 * rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (path, true) in enumerate(samples):
        r, c = divmod(k, pairs_per_row)
        disp, ov, cam, probs, idx = explain(cam_obj, read_image(path))
        ok = true is None or idx == true
        t = "?" if true is None else short(classes[true])
        axes[r, 2 * c].imshow(disp)
        axes[r, 2 * c].set_title(f"true: {t}", fontsize=9)
        axes[r, 2 * c + 1].imshow(ov)
        axes[r, 2 * c + 1].set_title(f"pred: {short(classes[idx])} ({probs[idx]:.1%})", fontsize=9,
                                     color="black" if ok else "red")
        if cam.max() == 0:
            print(f"warning: empty heatmap for {path}")
    fig.suptitle(f"Grad-CAM - {model_name} (layer: {cam_obj.layer_name}, input {cam_obj.size[0]}px)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"wrote {out_path}")


def compare_figure(cams, samples, classes, out_path):
    """cams: list of (model_name, GradCAM). Columns: original | one overlay per model."""
    n, m = len(samples), len(cams)
    fig, axes = plt.subplots(n, m + 1, figsize=(3.2 * (m + 1), 3.2 * n), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, (path, true) in enumerate(samples):
        img = read_image(path)
        axes[r, 0].imshow(img)
        axes[r, 0].set_title("true: " + ("?" if true is None else short(classes[true])), fontsize=9)
        for c, (name, cam_obj) in enumerate(cams, start=1):
            _, ov, _, probs, idx = explain(cam_obj, img)  # each model at its own input size
            ok = true is None or idx == true
            axes[r, c].imshow(ov)
            axes[r, c].set_title(f"{name}\n{short(classes[idx])} ({probs[idx]:.1%})", fontsize=9,
                                 color="black" if ok else "red")
    fig.suptitle("Grad-CAM comparison (red title = wrong prediction)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"wrote {out_path}")


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crop", required=True, choices=["potato", "tomato"])
    p.add_argument("--model", nargs="*", default=[],
                   help="model path(s) (.keras) or 'original'; several -> comparison figure")
    p.add_argument("--weights-only", choices=["original"],
                   help="use the original CNN rebuilt from src/common.py + original weights")
    p.add_argument("--layer", nargs="*", default=[],
                   help="target layer name(s), one per model in order ('auto' = detect)")
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image", help="explain a single arbitrary image instead of test samples")
    p.add_argument("--out", help="output PNG path (default under results/)")
    a = p.parse_args(argv)

    specs = list(a.model)
    if a.weights_only:
        specs.insert(0, "original")
    if not specs:
        p.error("give --model and/or --weights-only original")
    layers = list(a.layer) + ["auto"] * (len(specs) - len(a.layer))
    if len(layers) > len(specs):
        p.error("more --layer values than models")

    classes = common.load_split(a.crop)["classes"]
    cams = []
    for spec, layer in zip(specs, layers):
        model, name, perm = load_model(spec, a.crop)
        n_out = model.output_shape[-1]
        if n_out != len(classes):
            p.error(f"{spec}: model has {n_out} outputs but {a.crop} has {len(classes)} classes")
        cam_obj = GradCAM(model, None if layer == "auto" else layer, perm)
        print(f"{name}: input {cam_obj.size}, Grad-CAM layer '{cam_obj.layer_name}'")
        cams.append((name, cam_obj))

    if a.image:
        samples = [(a.image, None)]
    else:
        samples, _ = pick_test_images(a.crop, a.per_class, a.seed)

    os.makedirs(RESULTS, exist_ok=True)
    if len(cams) == 1:
        name, cam_obj = cams[0]
        suffix = "_" + os.path.splitext(os.path.basename(a.image))[0] if a.image else ""
        out = a.out or os.path.join(RESULTS, f"gradcam_{a.crop}_{name}{suffix}.png")
        grid_figure(cam_obj, name, samples, classes, out)
    else:
        suffix = "_" + os.path.splitext(os.path.basename(a.image))[0] if a.image else ""
        out = a.out or os.path.join(RESULTS, f"gradcam_{a.crop}_compare{suffix}.png")
        compare_figure(cams, samples, classes, out)


if __name__ == "__main__":
    main()
