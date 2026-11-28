"""Manifest loading, group-aware splits and the tf.data input pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_TO_IDX, DATA_DIR, IMG_SIZE

SPLITS = ("train", "val", "test")


def load_manifest(data_dir=DATA_DIR, splits=True):
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "manifest.csv")
    df["y"] = df.label.map(CLASS_TO_IDX)
    df["abspath"] = [str(data_dir / p) for p in df.path]
    if splits and (data_dir / "splits.csv").exists():
        df = df.merge(pd.read_csv(data_dir / "splits.csv"), on="id")
    return df


def group_split(df, fracs=(0.70, 0.15, 0.15), seed=42, group_col="group"):
    """Assign whole groups to train/val/test, roughly stratified per source+label.

    Each group is keyed by the *rarest* (source, label) stratum it contains, so
    scenes that hold one of the ~100 incorrectly-worn masks are balanced on that
    class rather than on the with_mask faces around them. Groups are then placed
    largest-first into whichever split is furthest below its target share.
    """
    rng = np.random.default_rng(seed)
    key = df.source + "/" + df.label
    totals = key.value_counts().to_dict()
    info = []
    for g, idx in df.groupby(group_col).indices.items():
        k = key.iloc[idx].value_counts()
        rare = min(k.index, key=lambda s: totals[s])
        info.append((g, int(k[rare]), rare, rng.random()))
    info.sort(key=lambda t: (totals[t[2]], -t[1], t[3]))  # rare strata first

    filled = {s: {k: 0 for k in totals} for s in SPLITS}
    assign = {}
    for g, n, k, _ in info:
        deficit = [(fracs[i] * totals[k] - filled[s][k]) / fracs[i] for i, s in enumerate(SPLITS)]
        s = SPLITS[int(np.argmax(deficit))]
        assign[g] = s
        idx = df.index[df[group_col] == g]
        for kk, c in key.loc[idx].value_counts().items():
            filled[s][kk] += c
    return df[group_col].map(assign)


def random_split(df, fracs=(0.70, 0.15, 0.15), seed=42):
    """Plain stratified image-level split - what most notebooks do. Leaky."""
    rng = np.random.default_rng(seed)
    out = pd.Series(index=df.index, dtype=object)
    for _, idx in df.groupby(["source", "label"]).groups.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        a = int(fracs[0] * len(idx))
        b = a + int(fracs[1] * len(idx))
        out[idx[:a]], out[idx[a:b]], out[idx[b:]] = "train", "val", "test"
    return out


# ---------------------------------------------------------------- tf.data

def _decode_resize(path, size):
    import tensorflow as tf
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0,1]
    # plain resize, no letterboxing: face crops are close to square and this is
    # exactly what faces.to_model_input does at inference
    return tf.image.resize(img, (size, size), antialias=True)


def _augment(img, size):
    import tensorflow as tf
    img = tf.image.random_flip_left_right(img)
    # random scale/shift: crop 80-100% of the face then resize back
    frac = tf.random.uniform([], 0.80, 1.0)
    c = tf.cast(frac * size, tf.int32)
    img = tf.image.random_crop(img, (c, c, 3))
    img = tf.image.resize(img, (size, size))
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    # occasional blur/downscale - FMD faces are tiny, RMFD crops are sharp
    if_small = tf.random.uniform([]) < 0.3
    small = tf.random.uniform([], 24, 64, dtype=tf.int32)
    img = tf.cond(if_small,
                  lambda: tf.image.resize(tf.image.resize(img, (small, small)), (size, size)),
                  lambda: img)
    return tf.clip_by_value(img, 0.0, 1.0)


def make_dataset(paths, labels=None, size=IMG_SIZE, batch=32, augment=False,
                 shuffle=False, sample_weights=None, seed=0):
    import tensorflow as tf
    paths = list(paths)
    cols = [paths]
    if labels is not None:
        cols.append(np.asarray(labels, np.int32))
    if sample_weights is not None:
        cols.append(np.asarray(sample_weights, np.float32))
    ds = tf.data.Dataset.from_tensor_slices(tuple(cols))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def load(*t):
        img = _decode_resize(t[0], size)
        if augment:
            img = _augment(img, size)
        img = img * 2.0 - 1.0  # MobileNetV2 range
        return (img,) + t[1:]

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def load_images(paths, size=IMG_SIZE):
    """Eager numpy batch in [-1, 1] (for analysis scripts)."""
    ds = make_dataset(paths, size=size, batch=256)
    return np.concatenate([b[0].numpy() for b in ds])
