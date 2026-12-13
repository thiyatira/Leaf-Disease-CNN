"""Tomato leaf disease (10 classes): original CNN vs. retrained baseline vs. transfer learning.

Run from the repo root:
    ../venv/bin/python src/train_tomato.py            # resumes finished models if present
    ../venv/bin/python src/train_tomato.py --force    # retrain everything

Everything uses the fixed stratified split in splits/tomato.json (seed 42).
Outputs:
    results/tomato_train.log, results/tomato_results.json, results/tomato_results.md
    results/tomato_cm_<model>.png, results/tomato_curves_<model>.png
    models/tomato/{original_cnn_retrained,mobilenetv2,efficientnetb0}.keras
Decoded images are cached as uint8 .npy memmaps in ../data/cache/ (outside the repo).
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402
from tensorflow.keras import layers  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_ROOT, REPO, load_split, original_tomato_cnn  # noqa: E402

SEED = 42
CROP = "tomato"
RESULTS = os.path.join(REPO, "results")
MODELS = os.path.join(REPO, "models", "tomato")
CACHE = os.path.join(REPO, "..", "data", "cache")
HIST_DIR = os.path.join(RESULTS, "tomato_histories")
BATCH = 32

# The original notebook passed an explicit (non-alphabetical) class_names list to image_dataset_from_directory
# (Kaggle folder names), so the pre-trained weights' output index i means NOTEBOOK_CLASS_ORDER[i].
NOTEBOOK_CLASS_ORDER = [
    "Tomato___Target_Spot", "Tomato___Tomato_mosaic_virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___healthy", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
]

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
os.makedirs(HIST_DIR, exist_ok=True)

log = logging.getLogger("train_tomato")
log.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
for _h in (logging.FileHandler(os.path.join(RESULTS, "tomato_train.log")), logging.StreamHandler(sys.stdout)):
    _h.setFormatter(_fmt)
    log.addHandler(_h)


# --------------------------------------------------------------------------- data
def build_cache(split, sizes=(128, 224)):
    """Decode every image once, resize (bilinear, like make_dataset) and store as uint8 memmaps."""
    out = {}
    todo = []
    for part in ("train", "val", "test"):
        for s in sizes:
            path = os.path.join(CACHE, f"{CROP}_{part}_{s}.npy")
            done = path + ".done"
            n = len(split[part])
            if os.path.exists(done) and open(done).read().strip() == str(n):
                out[(part, s)] = np.load(path, mmap_mode="r")
            else:
                todo.append((part, s, path, done, n))
    parts = sorted({t[0] for t in todo})
    for part in parts:
        items = split[part]
        n = len(items)
        t0 = time.time()
        log.info("Caching %s (%d images) at sizes %s ...", part, n, sizes)
        mms = {s: np.lib.format.open_memmap(os.path.join(CACHE, f"{CROP}_{part}_{s}.npy"), mode="w+",
                                            dtype=np.uint8, shape=(n, s, s, 3)) for s in sizes}
        paths = [os.path.join(DATA_ROOT, p) for p, _ in items]

        def _load(p):
            img = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
            return tuple(tf.cast(tf.clip_by_value(tf.round(tf.image.resize(img, (s, s))), 0, 255), tf.uint8)
                         for s in sizes)

        ds = tf.data.Dataset.from_tensor_slices(paths).map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(256)
        i = 0
        for batch in ds:
            b = batch[0].shape[0]
            for s, arr in zip(sizes, batch):
                mms[s][i:i + b] = arr.numpy()
            i += b
        for s in sizes:
            mms[s].flush()
            del mms[s]
            path = os.path.join(CACHE, f"{CROP}_{part}_{s}.npy")
            with open(path + ".done", "w") as f:
                f.write(str(n))
            out[(part, s)] = np.load(path, mmap_mode="r")
        log.info("  cached %s in %.0fs", part, time.time() - t0)
    return out


class ArraySeq(tf.keras.utils.PyDataset):
    """Batches from a uint8 memmap, returned as float32 in [0, 255] (same contract as make_dataset)."""

    def __init__(self, x, y, batch_size=BATCH, shuffle=False, seed=SEED):
        super().__init__(workers=1, use_multiprocessing=False)
        self.x, self.y, self.bs, self.shuffle = x, np.asarray(y, dtype=np.int32), batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.idx = np.arange(len(self.y))
        if shuffle:
            self.rng.shuffle(self.idx)

    def __len__(self):
        return int(np.ceil(len(self.y) / self.bs))

    def __getitem__(self, i):
        sel = np.sort(self.idx[i * self.bs:(i + 1) * self.bs])
        return self.x[sel].astype(np.float32), self.y[sel]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.idx)


# --------------------------------------------------------------------------- models
def build_transfer(name, num_classes):
    """Flat functional model: raw [0,255] -> aug -> preprocess -> backbone (top-level layers) -> head."""
    inp = layers.Input((224, 224, 3), name="image")
    x = layers.RandomFlip("horizontal_and_vertical", name="aug_flip")(inp)
    x = layers.RandomRotation(0.2, name="aug_rotate")(x)
    if name == "mobilenetv2":
        # == tf.keras.applications.mobilenet_v2.preprocess_input (x / 127.5 - 1), as a serialisable layer
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(x)
        backbone = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x)
        last_conv = "out_relu"
    elif name == "efficientnetb0":
        # efficientnet.preprocess_input is the identity: EfficientNetB0 rescales/normalises [0,255] internally
        backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=x)
        last_conv = "top_activation"
    else:
        raise ValueError(name)
    # backbone.layers traces back to the model Input, so drop our own aug/preprocess layers
    ours = {"aug_flip", "aug_rotate", "mobilenetv2_preprocess"}
    backbone_layers = [l for l in backbone.layers if not isinstance(l, layers.InputLayer) and l.name not in ours]
    for l in backbone_layers:
        l.trainable = False
    y = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    y = layers.Dropout(0.2, name="head_dropout")(y)
    out = layers.Dense(num_classes, activation="softmax", name="predictions")(y)
    model = tf.keras.Model(inp, out, name=name)
    model.get_layer(last_conv)  # raises if the Grad-CAM layer is missing from the top-level graph
    return model, backbone_layers, last_conv


class LogEpoch(tf.keras.callbacks.Callback):
    def __init__(self, tag):
        super().__init__()
        self.tag, self.t0 = tag, None

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        m = " ".join(f"{k}={v:.4f}" for k, v in (logs or {}).items() if k != "learning_rate")
        log.info("[%s] epoch %d (%.0fs) %s", self.tag, epoch + 1, time.time() - self.t0, m)


def fit(model, tr, va, epochs, patience, tag, initial_epoch=0):
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
           LogEpoch(tag)]
    t0 = time.time()
    h = model.fit(tr, validation_data=va, epochs=initial_epoch + epochs, initial_epoch=initial_epoch,
                  callbacks=cbs, verbose=0)
    return {k: [float(v) for v in vals] for k, vals in h.history.items()}, time.time() - t0


# --------------------------------------------------------------------------- evaluation
def predict(model, seq):
    return model.predict(seq, verbose=0).argmax(1)


def inference_ms(model, x_sample, n_single=50, n_batch=3):
    """Batch-1 latency (median over n_single calls) and batch-32 ms/image, CPU."""
    f = tf.function(lambda t: model(t, training=False))
    one = tf.constant(x_sample[:1].astype(np.float32))
    bat = tf.constant(x_sample[:32].astype(np.float32))
    for _ in range(3):
        f(one)
        f(bat)
    ts = []
    for _ in range(n_single):
        t0 = time.perf_counter()
        f(one).numpy()
        ts.append(time.perf_counter() - t0)
    tb = []
    for _ in range(n_batch):
        t0 = time.perf_counter()
        f(bat).numpy()
        tb.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts)), 1000 * float(np.median(tb)) / 32


def plot_cm(cm, classes, title, path):
    short = [c.replace("Tomato___", "").replace("_", " ") for c in classes]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), short, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curves(hist, title, path, stage_break=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(hist["loss"]) + 1)
    for ax, k in zip(axes, ("accuracy", "loss")):
        ax.plot(ep, hist[k], label=f"train {k}")
        ax.plot(ep, hist[f"val_{k}"], label=f"val {k}")
        if stage_break:
            ax.axvline(stage_break + 0.5, color="gray", ls="--", lw=1, label="start fine-tuning")
        ax.set_xlabel("epoch")
        ax.set_title(k)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(key, label, model, test_x, test_y, classes, notes, out_map=None):
    """out_map[i] = our class index for model output i (only needed for the notebook's weights)."""
    seq = ArraySeq(test_x, test_y, batch_size=64)
    pred = predict(model, seq)
    if out_map is not None:
        pred = np.asarray(out_map)[pred]
    acc = float((pred == np.asarray(test_y)).mean())
    mf1 = float(f1_score(test_y, pred, average="macro"))
    rep = classification_report(test_y, pred, target_names=classes, digits=4, output_dict=True, zero_division=0)
    rep_txt = classification_report(test_y, pred, target_names=classes, digits=4, zero_division=0)
    cm = confusion_matrix(test_y, pred, labels=list(range(len(classes))))
    single, batched = inference_ms(model, test_x)
    log.info("=== %s: test acc=%.4f macro-F1=%.4f params=%d infer=%.1f ms/img (bs1) %.2f ms/img (bs32)",
             label, acc, mf1, model.count_params(), single, batched)
    log.info("Per-class report for %s:\n%s", label, rep_txt)
    plot_cm(cm, classes, f"{label} - test acc {acc:.4f}", os.path.join(RESULTS, f"tomato_cm_{key}.png"))
    return {
        "label": label,
        "test_accuracy": acc,
        "macro_f1": mf1,
        "params_total": int(model.count_params()),
        "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "infer_ms_per_image_batch1": single,
        "infer_ms_per_image_batch32": batched,
        "per_class": rep,
        "confusion_matrix": cm.tolist(),
        "notes": notes,
    }


def verify_reload(path, ref_acc, test_x, test_y):
    m = tf.keras.models.load_model(path)
    pred = predict(m, ArraySeq(test_x, test_y, batch_size=64))
    acc = float((pred == np.asarray(test_y)).mean())
    ok = abs(acc - ref_acc) < 1e-9
    log.info("Reload check %s: acc=%.4f (expected %.4f) -> %s", os.path.basename(path), acc, ref_acc,
             "OK" if ok else "MISMATCH")
    return {"reloaded_test_accuracy": acc, "reload_matches": ok}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="retrain even if a saved model exists")
    ap.add_argument("--cnn-epochs", type=int, default=40)
    ap.add_argument("--stage1-epochs", type=int, default=8)
    ap.add_argument("--stage2-epochs", type=int, default=5)
    ap.add_argument("--unfreeze", type=int, default=30)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    log.info("TensorFlow %s, devices: %s, args: %s", tf.__version__, tf.config.list_physical_devices(), vars(args))
    split = load_split(CROP)
    classes = split["classes"]
    nc = len(classes)
    y = {p: [l for _, l in split[p]] for p in ("train", "val", "test")}
    log.info("Split sizes: train=%d val=%d test=%d", *(len(y[p]) for p in ("train", "val", "test")))
    cache = build_cache(split)

    results_path = os.path.join(RESULTS, "tomato_results.json")
    results = {}
    if os.path.exists(results_path) and not args.force:
        results = json.load(open(results_path)).get("models", {})

    def save_results():
        json.dump({"crop": CROP, "classes": classes, "seed": SEED,
                   "split_sizes": {p: len(y[p]) for p in y}, "models": results},
                  open(results_path, "w"), indent=2)

    tx128, tx224 = cache[("test", 128)], cache[("test", 224)]

    # 1) original weights ---------------------------------------------------------------
    m = original_tomato_cnn(nc, 128)
    m.load_weights(os.path.join(MODELS, "to.weights.h5"))
    out_map = [classes.index(c) for c in NOTEBOOK_CLASS_ORDER]
    r = evaluate("original_pretrained", "Original CNN (pre-trained weights)", m, tx128, y["test"], classes,
                 "Weights from the original notebook (75 epochs on its own batch-level split). That training set "
                 "very likely overlaps our test images, so this number may be optimistic. The notebook used its own "
                 "class order, so outputs are remapped to the alphabetical order of splits/tomato.json.",
                 out_map=out_map)
    r.update({"train_time_s": None, "epochs_run": 75, "input_size": 128})
    results["original_pretrained"] = r
    save_results()

    # 2) original architecture retrained on our split -----------------------------------
    key = "original_cnn_retrained"
    path = os.path.join(MODELS, f"{key}.keras")
    hpath = os.path.join(HIST_DIR, f"{key}.json")
    if os.path.exists(path) and os.path.exists(hpath) and not args.force:
        log.info("Loading existing %s (use --force to retrain)", path)
        m = tf.keras.models.load_model(path)
        meta = json.load(open(hpath))
    else:
        tf.keras.utils.set_random_seed(SEED)
        m = original_tomato_cnn(nc, 128)
        m.compile(optimizer=tf.keras.optimizers.Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        tr = ArraySeq(cache[("train", 128)], y["train"], shuffle=True)
        va = ArraySeq(cache[("val", 128)], y["val"])
        hist, tt = fit(m, tr, va, args.cnn_epochs, 6, key)
        m.save(path)
        meta = {"history": hist, "train_time_s": tt}
        json.dump(meta, open(hpath, "w"))
    plot_curves(meta["history"], "Original CNN retrained on fixed split", os.path.join(RESULTS, f"tomato_curves_{key}.png"))
    r = evaluate(key, "Original CNN (retrained, our split)", m, tx128, y["test"], classes,
                 f"Same architecture, trained from scratch on splits/tomato.json; Adam 1e-3, batch 32, max "
                 f"{args.cnn_epochs} epochs, EarlyStopping(val_loss, patience 6, restore best).")
    r.update({"train_time_s": meta["train_time_s"], "epochs_run": len(meta["history"]["loss"]), "input_size": 128})
    r.update(verify_reload(path, r["test_accuracy"], tx128, y["test"]))
    results[key] = r
    save_results()

    # 3) transfer learning --------------------------------------------------------------
    for key, label in (("mobilenetv2", "MobileNetV2 (ImageNet, fine-tuned)"),
                       ("efficientnetb0", "EfficientNetB0 (ImageNet, fine-tuned)")):
        path = os.path.join(MODELS, f"{key}.keras")
        hpath = os.path.join(HIST_DIR, f"{key}.json")
        tr = ArraySeq(cache[("train", 224)], y["train"], shuffle=True)
        va = ArraySeq(cache[("val", 224)], y["val"])
        if os.path.exists(path) and os.path.exists(hpath) and not args.force:
            log.info("Loading existing %s (use --force to retrain)", path)
            m = tf.keras.models.load_model(path)
            meta = json.load(open(hpath))
            last_conv = meta["last_conv"]
        else:
            tf.keras.utils.set_random_seed(SEED)
            m, bb_layers, last_conv = build_transfer(key, nc)
            log.info("%s: %d top-level layers, Grad-CAM layer '%s' found, output %s", key, len(m.layers),
                     last_conv, m.get_layer(last_conv).output.shape)
            m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
            h1, t1 = fit(m, tr, va, args.stage1_epochs, 3, f"{key} stage1")
            n1 = len(h1["loss"])
            # Stage 2: unfreeze the top N backbone layers, but keep BatchNorm frozen (inference mode)
            unfrozen = []
            for l in bb_layers[-args.unfreeze:]:
                if not isinstance(l, layers.BatchNormalization) and l.weights:
                    l.trainable = True
                    unfrozen.append(l.name)
            log.info("%s stage2: unfroze %d weighted non-BN layers of top %d: %s", key, len(unfrozen),
                     args.unfreeze, unfrozen)
            m.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
            h2, t2 = fit(m, tr, va, args.stage2_epochs, 2, f"{key} stage2", initial_epoch=n1)
            hist = {k: h1[k] + h2.get(k, []) for k in h1}
            m.save(path)
            meta = {"history": hist, "train_time_s": t1 + t2, "stage1_epochs": n1, "stage1_time_s": t1,
                    "stage2_epochs": len(h2["loss"]), "stage2_time_s": t2, "last_conv": last_conv,
                    "unfrozen_layers": unfrozen}
            json.dump(meta, open(hpath, "w"))
        plot_curves(meta["history"], label, os.path.join(RESULTS, f"tomato_curves_{key}.png"),
                    stage_break=meta["stage1_epochs"])
        r = evaluate(key, label, m, tx224, y["test"], classes,
                     f"224px, ImageNet weights. Stage 1: frozen backbone, Adam 1e-3, {meta['stage1_epochs']} epochs. "
                     f"Stage 2: top {args.unfreeze} backbone layers unfrozen (BatchNorm kept frozen), Adam 1e-5, "
                     f"{meta['stage2_epochs']} epochs. Grad-CAM layer: '{last_conv}'.")
        r.update({"train_time_s": meta["train_time_s"], "epochs_run": len(meta["history"]["loss"]),
                  "stage1_epochs": meta["stage1_epochs"], "stage2_epochs": meta["stage2_epochs"],
                  "input_size": 224, "gradcam_layer": last_conv})
        r.update(verify_reload(path, r["test_accuracy"], tx224, y["test"]))
        results[key] = r
        save_results()

    write_markdown(results, classes, {p: len(y[p]) for p in y})
    log.info("Done. Results in %s", RESULTS)


def write_markdown(results, classes, sizes):
    order = ["original_pretrained", "original_cnn_retrained", "mobilenetv2", "efficientnetb0"]
    rows = [results[k] for k in order if k in results]
    L = ["# Tomato leaf disease classification - results", "",
         f"Fixed stratified split `splits/tomato.json`: train {sizes['train']} / val {sizes['val']} / "
         f"test {sizes['test']} images, 10 classes, seed {SEED}. All numbers are on the held-out test split. "
         "Inference timed on a shared CPU (another training job was running), so treat latency as approximate.", "",
         "| Model | Input | Test accuracy | Macro F1 | Params | Inference ms/img (batch 1) | ms/img (batch 32) | "
         "Epochs | Train time |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        tt = "n/a (from notebook)" if r["train_time_s"] is None else f"{r['train_time_s'] / 60:.1f} min"
        ep = str(r["epochs_run"])
        if "stage1_epochs" in r:
            ep = f"{r['stage1_epochs']} + {r['stage2_epochs']}"
        L.append(f"| {r['label']} | {r['input_size']}px | {r['test_accuracy'] * 100:.2f}% | {r['macro_f1']:.4f} | "
                 f"{r['params_total']:,} | {r['infer_ms_per_image_batch1']:.1f} | "
                 f"{r['infer_ms_per_image_batch32']:.2f} | {ep} | {tt} |")
    L += ["", "The original notebook reported 87.5% test accuracy on its own (batch-level) split after 75 epochs.", "",
          "**Caveat:** the *Original CNN (pre-trained weights)* row uses the notebook's weights, whose training set "
          "was drawn from the same PlantVillage images and very likely overlaps our test split, so it may be "
          "optimistic. *Original CNN (retrained)* is the fair baseline for the same architecture.", "",
          "## Per-class F1 (test)", "",
          "| Class | " + " | ".join(r["label"] for r in rows) + " | Support |",
          "|---|" + "---|" * (len(rows) + 1)]
    for c in classes:
        sup = int(rows[0]["per_class"][c]["support"])
        L.append(f"| {c.replace('Tomato___', '')} | " +
                 " | ".join(f"{r['per_class'][c]['f1-score']:.4f}" for r in rows) + f" | {sup} |")
    L += ["", "## Notes", ""]
    for r in rows:
        extra = ""
        if "reload_matches" in r:
            extra = (f" Reload check: `tf.keras.models.load_model` gives {r['reloaded_test_accuracy'] * 100:.2f}% "
                     f"({'matches' if r['reload_matches'] else 'DOES NOT match'}).")
        L.append(f"- **{r['label']}**: {r['notes']}{extra}")
    L += ["", "Confusion matrices: `results/tomato_cm_<model>.png`; training curves: `results/tomato_curves_<model>.png`."]
    with open(os.path.join(RESULTS, "tomato_results.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
