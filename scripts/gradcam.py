"""Class activation maps for the main model.

With a GAP -> Dense head, Grad-CAM reduces exactly to the original CAM
(Zhou et al. 2016): the map for class c is sum_k W[k, c] * A_k. So no gradients
are needed, just the last feature map and the dense kernel.

Also reports how much of the positive CAM mass falls in the lower half of the
crop (mouth/nose region) per true class, as a quick check that the model looks
at the mask and not at background or hair.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.models import quiet_tf  # noqa: E402

quiet_tf()
import keras  # noqa: E402

from facemask.config import CLASSES, ROOT  # noqa: E402
from facemask.data import load_manifest  # noqa: E402
from facemask.faces import to_model_input  # noqa: E402


def cam_model(model):
    base = next(lay for lay in model.layers if isinstance(lay, keras.Model))
    w, b = model.get_layer("logits").get_weights()
    return base, w, b


def cams(base, w, b, x):
    feats = base(x / 127.5 - 1.0, training=False).numpy()        # (N, h, w, K)
    logits = feats.mean((1, 2)) @ w + b
    maps = np.einsum("nhwk,kc->nhwc", feats, w)                    # (N, h, w, C)
    return logits, maps


def main(run="mnv2_ft"):
    model = keras.models.load_model(ROOT / "runs" / run / "model.keras", compile=False)
    base, w, b = cam_model(model)
    df = load_manifest()
    t = df[df.split == "test"].reset_index(drop=True)
    size = model.input_shape[1]
    x = np.stack([to_model_input(cv2.imread(p), size) for p in t.abspath])

    logits, maps = [], []
    for i in range(0, len(x), 128):
        lo, mp = cams(base, w, b, x[i:i + 128])
        logits.append(lo)
        maps.append(mp)
    logits, maps = np.concatenate(logits), np.concatenate(maps)
    pred = logits.argmax(1)

    # lower-half share of the positive evidence for the predicted class
    m = np.maximum(np.take_along_axis(maps, pred[:, None, None, None], 3)[..., 0], 0)
    h = m.shape[1]
    lower = m[:, h // 2:, :].sum((1, 2)) / (m.sum((1, 2)) + 1e-9)
    stats = {}
    for k, c in enumerate(CLASSES):
        sel = (t.y.values == k) & (pred == k)
        stats[c] = {"n_correct": int(sel.sum()), "lower_half_share_mean": float(lower[sel].mean()),
                    "lower_half_share_median": float(np.median(lower[sel]))}
    print(stats)
    json.dump(stats, open(ROOT / "reports" / "cam_stats.json", "w"), indent=1)

    # figure: per class, 4 correct + 2 errors (if any)
    rng = np.random.default_rng(3)
    rows = []
    for k, c in enumerate(CLASSES):
        ok = np.nonzero((t.y.values == k) & (pred == k) & (t.face_w.values >= 40))[0]
        bad = np.nonzero((t.y.values == k) & (pred != k))[0]
        pick = list(rng.choice(ok, min(4, len(ok)), replace=False))
        pick += list(rng.choice(bad, min(2, len(bad)), replace=False)) if len(bad) else []
        rows.append((c, pick))

    ncol = max(len(p) for _, p in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.75 * ncol, 2.0 * len(rows)))
    for r, (c, pick) in enumerate(rows):
        for j in range(ncol):
            ax = axes[r, j]
            ax.axis("off")
            if j >= len(pick):
                continue
            i = pick[j]
            img = x[i].astype(np.uint8)
            hm = cv2.resize(np.maximum(maps[i, :, :, pred[i]], 0), (size, size),
                            interpolation=cv2.INTER_CUBIC)
            hm = hm / (hm.max() + 1e-9)
            ax.imshow(img)
            ax.imshow(hm, cmap="jet", alpha=0.4)
            col = "green" if pred[i] == t.y.values[i] else "red"
            ax.set_title(f"pred: {CLASSES[pred[i]].replace('_', ' ')}", fontsize=7, color=col)
        axes[r, 0].text(-0.15, 0.5, c.replace("_", " "), transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "cam_examples.png", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
