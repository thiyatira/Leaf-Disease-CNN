"""Potato leaf disease: original CNN vs. retrained baseline vs. transfer learning.

Run from the repo root:
    ../venv/bin/python src/train_potato.py

Every model is evaluated on the same fixed stratified test split (splits/potato.json).
Outputs go to results/ (json, md, plots, log) and models/potato/ (.keras files).
"""
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow.keras import layers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, load_split, make_dataset, original_potato_cnn  # noqa: E402

SEED = 42
BATCH = 32
RESULTS = os.path.join(REPO, "results")
MODELS = os.path.join(REPO, "models", "potato")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()

    def isatty(self):
        return False


_logf = open(os.path.join(RESULTS, "potato_train.log"), "w")
sys.stdout = Tee(sys.__stdout__, _logf)
sys.stderr = Tee(sys.__stderr__, _logf)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


tf.keras.utils.set_random_seed(SEED)

split = load_split("potato")
CLASSES = split["classes"]
SHORT = [c.replace("Potato___", "") for c in CLASSES]
y_test = np.array([l for _, l in split["test"]])
log(f"TF {tf.__version__}; train/val/test = {len(split['train'])}/{len(split['val'])}/{len(split['test'])}")


def datasets(size):
    return (
        make_dataset(split["train"], size, BATCH, shuffle=True, seed=SEED),
        make_dataset(split["val"], size, BATCH),
        make_dataset(split["test"], size, BATCH),
    )


def predict(model, ds):
    return np.argmax(model.predict(ds, verbose=0), axis=1)


def latency_ms(model, size, n=50, warmup=5):
    """Mean single-image (batch=1) CPU inference latency, ms/image."""
    imgs = []
    for x, _ in make_dataset(split["test"][: n + warmup], size, 1):
        imgs.append(x)
    for x in imgs[:warmup]:
        model(x, training=False)
    t = time.perf_counter()
    for x in imgs[warmup:]:
        model(x, training=False).numpy()
    return (time.perf_counter() - t) / n * 1000


def plot_cm(cm, key, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(SHORT)), SHORT, rotation=30, ha="right")
    ax.set_yticks(range(len(SHORT)), SHORT)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f"potato_cm_{key}.png"), dpi=120)
    plt.close(fig)


def plot_curves(hist, key, title, stage_break=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ep = np.arange(1, len(hist["loss"]) + 1)
    for ax, m in zip(axes, ["accuracy", "loss"]):
        ax.plot(ep, hist[m], label=f"train {m}")
        ax.plot(ep, hist[f"val_{m}"], label=f"val {m}")
        if stage_break:
            ax.axvline(stage_break + 0.5, color="gray", ls="--", lw=1, label="start fine-tune")
        ax.set_xlabel("epoch")
        ax.set_title(m)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f"potato_curves_{key}.png"), dpi=120)
    plt.close(fig)


def evaluate(model, key, name, size, train_time_s=None, epochs=None, note=None):
    _, _, test_ds = datasets(size)
    y_pred = predict(model, test_ds)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, target_names=SHORT, digits=4, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    lat = latency_ms(model, size)
    plot_cm(cm, key, f"{name}\nacc={acc:.4f}")
    log(f"== {name}: test acc {acc:.4f}, macro F1 {f1:.4f}, {lat:.1f} ms/img")
    log("\n" + classification_report(y_test, y_pred, target_names=SHORT, digits=4))
    return {
        "key": key,
        "name": name,
        "image_size": size,
        "test_accuracy": float(acc),
        "macro_f1": float(f1),
        "per_class": {k: report[k] for k in SHORT},
        "confusion_matrix": cm.tolist(),
        "params": int(model.count_params()),
        "inference_ms_per_image_cpu_batch1": float(lat),
        "train_time_s": None if train_time_s is None else float(train_time_s),
        "epochs_run": epochs,
        "note": note,
    }


class EpochLog(tf.keras.callbacks.Callback):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        log(f"{self.tag} epoch {epoch + 1}: " + ", ".join(f"{k}={v:.4f}" for k, v in logs.items()))


def early(patience):
    return tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)


def check_reload(path, acc, size):
    m = tf.keras.models.load_model(path)
    _, _, test_ds = datasets(size)
    acc2 = accuracy_score(y_test, predict(m, test_ds))
    ok = abs(acc2 - acc) < 1e-9
    log(f"reload {os.path.basename(path)}: acc {acc2:.4f} (orig {acc:.4f}) -> {'OK' if ok else 'MISMATCH'}")
    return {"path": os.path.relpath(path, REPO), "reloaded_test_accuracy": float(acc2), "match": bool(ok)}


results = []

# ---------------------------------------------------------------- 1. original weights
log("### 1. Original CNN with the notebook's pre-trained weights")
orig = original_potato_cnn()
orig.load_weights(os.path.join(MODELS, "po.weights.h5"))
results.append(evaluate(
    orig, "original_pretrained", "Original CNN (pre-trained weights)", 256,
    note="Trained by the original notebook on its own batch-level split of the same PlantVillage "
         "potato images; its training data very likely overlaps our test split, so this number "
         "may be optimistic (not a clean held-out estimate).",
))
del orig

# ---------------------------------------------------------------- 2. retrained baseline
log("### 2. Original CNN architecture retrained from scratch on our split")
tf.keras.utils.set_random_seed(SEED)
train_ds, val_ds, _ = datasets(256)
base = original_potato_cnn()
base.compile(optimizer=tf.keras.optimizers.Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
t0 = time.time()
h = base.fit(train_ds, validation_data=val_ds, epochs=50, verbose=0,
             callbacks=[early(8), EpochLog("orig_cnn")])
tt = time.time() - t0
plot_curves(h.history, "original_cnn_retrained", "Original CNN (retrained on our split)")
r = evaluate(base, "original_cnn_retrained", "Original CNN (retrained, our split)", 256, tt, len(h.history["loss"]))
p = os.path.join(MODELS, "original_cnn_retrained.keras")
base.save(p)
r["reload_check"] = check_reload(p, r["test_accuracy"], 256)
results.append(r)
del base


# ---------------------------------------------------------------- 3. transfer learning
def build_transfer(arch):
    """Flat functional model: raw [0,255] input -> augmentation -> preprocess -> backbone -> head.

    The backbone is built with input_tensor=..., so all of its layers live in the top-level
    graph (model.get_layer('out_relu') / 'top_activation' works directly for Grad-CAM).
    """
    inp = layers.Input((224, 224, 3), name="image")
    x = layers.RandomFlip("horizontal_and_vertical", name="aug_flip")(inp)
    x = layers.RandomRotation(0.2, name="aug_rotate")(x)
    if arch == "mobilenetv2":
        # == tf.keras.applications.mobilenet_v2.preprocess_input (x / 127.5 - 1)
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
        backbone = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_tensor=x, input_shape=(224, 224, 3))
        last_conv = "out_relu"
    else:
        # efficientnet.preprocess_input is the identity: EfficientNetB0 rescales/normalizes
        # internally (its own Rescaling + Normalization layers), so it takes [0,255] directly.
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_tensor=x, input_shape=(224, 224, 3))
        last_conv = "top_activation"
    own = {"image", "aug_flip", "aug_rotate", "preprocess"}
    bb_layers = [l for l in backbone.layers if l.name not in own and not isinstance(l, layers.InputLayer)]
    y = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    y = layers.Dropout(0.2, name="head_dropout")(y)
    out = layers.Dense(len(CLASSES), activation="softmax", name="predictions")(y)
    model = tf.keras.Model(inp, out, name=arch)
    model.get_layer(last_conv)  # raises if the Grad-CAM layer name is wrong
    return model, bb_layers, last_conv


def check_preprocess():
    x = np.random.RandomState(0).uniform(0, 255, (2, 8, 8, 3)).astype("float32")
    a = tf.keras.applications.mobilenet_v2.preprocess_input(x.copy())
    b = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x).numpy()
    c = tf.keras.applications.efficientnet.preprocess_input(x.copy())
    log(f"preprocess check: mobilenet max|diff|={np.abs(a - b).max():.2e}, "
        f"efficientnet identity max|diff|={np.abs(c - x).max():.2e}")


check_preprocess()

for arch, pretty in [("mobilenetv2", "MobileNetV2 (ImageNet, fine-tuned)"),
                     ("efficientnetb0", "EfficientNetB0 (ImageNet, fine-tuned)")]:
    log(f"### 3. Transfer learning: {arch}")
    tf.keras.utils.set_random_seed(SEED)
    train_ds, val_ds, _ = datasets(224)
    model, bb_layers, last_conv = build_transfer(arch)
    log(f"{arch}: {len(model.layers)} top-level layers, Grad-CAM layer '{last_conv}' found")

    # Stage 1: frozen backbone, train head only.
    for l in bb_layers:
        l.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    log(f"stage 1 trainable params: {sum(int(np.prod(w.shape)) for w in model.trainable_weights)}")
    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=10, verbose=0,
                   callbacks=[early(3), EpochLog(f"{arch} s1")])

    # Stage 2: unfreeze top 30 backbone layers, BatchNorm stays frozen (inference mode).
    for l in bb_layers[-30:]:
        if not isinstance(l, layers.BatchNormalization):
            l.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    log(f"stage 2 trainable params: {sum(int(np.prod(w.shape)) for w in model.trainable_weights)}")
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=8, verbose=0,
                   callbacks=[early(3), EpochLog(f"{arch} s2")])
    tt = time.time() - t0

    hist = {k: h1.history[k] + h2.history[k] for k in h1.history}
    plot_curves(hist, arch, pretty, stage_break=len(h1.history["loss"]))
    r = evaluate(model, arch, pretty, 224, tt,
                 f"{len(h1.history['loss'])} frozen + {len(h2.history['loss'])} fine-tune")
    r["gradcam_layer"] = last_conv
    p = os.path.join(MODELS, f"{arch}.keras")
    model.save(p)
    r["reload_check"] = check_reload(p, r["test_accuracy"], 224)
    results.append(r)
    del model
    tf.keras.backend.clear_session()

# ---------------------------------------------------------------- 4. reports
with open(os.path.join(RESULTS, "potato_results.json"), "w") as f:
    json.dump({"split": "splits/potato.json", "seed": SEED, "classes": CLASSES,
               "n_test": int(len(y_test)), "models": results}, f, indent=2)


def fmt_time(s):
    return "-" if s is None else f"{s / 60:.1f} min"


lines = [
    "# Potato leaf disease - model comparison",
    "",
    f"Same fixed stratified split for all models (`splits/potato.json`: train {len(split['train'])} / "
    f"val {len(split['val'])} / test {len(split['test'])}), seed {SEED}. Metrics are on the test split.",
    "",
    "| Model | Input | Test acc | Macro F1 | Params | CPU ms/img (batch 1) | Train time | Epochs |",
    "|---|---|---|---|---|---|---|---|",
]
for r in results:
    star = " *" if r["key"] == "original_pretrained" else ""
    lines.append(
        f"| {r['name']}{star} | {r['image_size']}px | {r['test_accuracy'] * 100:.2f}% | {r['macro_f1']:.4f} | "
        f"{r['params'] / 1e6:.2f}M | {r['inference_ms_per_image_cpu_batch1']:.1f} | {fmt_time(r['train_time_s'])} | "
        f"{r['epochs_run'] or '-'} |"
    )
lines += [
    "",
    "\\* " + results[0]["note"],
    "",
    "Inference latency was measured on a shared CPU (another training job ran concurrently), "
    "so treat it as a relative comparison only. Train time is also affected.",
    "",
    "## Per-class F1 (test)",
    "",
    "| Model | " + " | ".join(SHORT) + " |",
    "|---|" + "---|" * len(SHORT),
]
for r in results:
    lines.append(f"| {r['name']} | " + " | ".join(f"{r['per_class'][c]['f1-score']:.4f}" for c in SHORT) + " |")
lines += ["", "## Saved models (reload check)", ""]
for r in results:
    if "reload_check" in r:
        rc = r["reload_check"]
        lines.append(f"- `{rc['path']}`: reloaded test acc {rc['reloaded_test_accuracy'] * 100:.2f}% "
                     f"({'matches' if rc['match'] else 'DOES NOT match'})")
with open(os.path.join(RESULTS, "potato_results.md"), "w") as f:
    f.write("\n".join(lines) + "\n")

log("\n".join(lines))
log("done")
