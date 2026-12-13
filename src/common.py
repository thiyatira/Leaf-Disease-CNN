"""Shared helpers: fixed train/val/test splits and the original CNN architectures."""
import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get(
    "PLANTVILLAGE_DIR", os.path.join(REPO, "..", "data", "pv", "raw", "color")
)


def load_split(crop):
    """crop: 'potato' or 'tomato'. Returns dict with classes, train, val, test ([relpath, label])."""
    with open(os.path.join(REPO, "splits", f"{crop}.json")) as f:
        return json.load(f)


def make_dataset(items, image_size, batch_size, shuffle=False, seed=42):
    """Images are returned as float32 in [0, 255]; each model does its own preprocessing."""
    paths = [os.path.join(DATA_ROOT, p) for p, _ in items]
    labels = [l for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def _load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (image_size, image_size))
        return img, label

    return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(
        tf.data.AUTOTUNE
    )


def _augment():
    return tf.keras.Sequential(
        [layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.2)],
        name="augmentation",
    )


def original_potato_cnn(num_classes=3, image_size=256):
    """Same architecture as the original notebook's potato model (6 conv blocks)."""
    m = models.Sequential(
        [
            layers.Input((image_size, image_size, 3)),
            layers.Resizing(image_size, image_size),
            layers.Rescaling(1.0 / 255),
            _augment(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            *[l for _ in range(5) for l in (layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D())],
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="original_potato_cnn",
    )
    return m


def original_tomato_cnn(num_classes=10, image_size=128):
    """Same architecture as the original notebook's tomato model (4 conv blocks + dropout)."""
    blocks = []
    for f in (32, 64, 64, 128):
        blocks += [
            layers.Conv2D(f, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
        ]
    return models.Sequential(
        [
            layers.Input((image_size, image_size, 3)),
            layers.Resizing(image_size, image_size),
            layers.Rescaling(1.0 / 255),
            _augment(),
            *blocks,
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="original_tomato_cnn",
    )
