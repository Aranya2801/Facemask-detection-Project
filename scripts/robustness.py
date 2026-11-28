"""Accuracy under common image corruptions (test split, main model).

Severity levels are picked to resemble CCTV conditions rather than ImageNet-C
exactly: heavy JPEG, low light, motion-free blur and very low face resolution.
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
from facemask.classifier import MaskClassifier  # noqa: E402
from facemask.config import ROOT  # noqa: E402
from facemask.data import load_manifest  # noqa: E402
from facemask.faces import to_model_input  # noqa: E402
from sklearn.metrics import recall_score  # noqa: E402

rng = np.random.default_rng(0)


def blur(img, s):
    return cv2.GaussianBlur(img, (0, 0), s)


def noise(img, s):
    return np.clip(img + rng.normal(0, s * 255, img.shape), 0, 255).astype(np.uint8)


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def dark(img, f):
    # darken + sensor noise, roughly what an underexposed camera gives
    out = img.astype(np.float32) * f
    return np.clip(out + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def lowres(img, px):
    h, w = img.shape[:2]
    s = px / max(h, w)
    if s >= 1:
        return img
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


CORRUPTIONS = {
    "gaussian blur (sigma)": (blur, [1, 2, 3]),
    "gaussian noise (std)": (noise, [0.04, 0.08, 0.16]),
    "jpeg (quality)": (jpeg, [30, 15, 5]),
    "low light (gain)": (dark, [0.5, 0.25, 0.12]),
    "face size (px)": (lowres, [32, 20, 12]),
}


def main(run="mnv2_ft"):
    df = load_manifest()
    t = df[(df.split == "test")].reset_index(drop=True)
    imgs = [cv2.imread(p) for p in t.abspath]
    clf = MaskClassifier(ROOT / "runs" / run / "model.keras", calibration=None)
    y = t.y.values

    def score(fn=None, lvl=None):
        pred = []
        for i in range(0, len(imgs), 128):  # stream batches; 16 corrupted copies don't fit in RAM
            x = np.stack([to_model_input(fn(im, lvl) if fn else im, clf.size)
                          for im in imgs[i:i + 128]])
            pred.append(clf.logits(x).argmax(1))
        pred = np.concatenate(pred)
        return {"bal_acc": float(recall_score(y, pred, average="macro")),
                "acc": float((pred == y).mean()),
                "recall": [float(((pred == k) & (y == k)).sum() / (y == k).sum()) for k in range(3)]}

    res = {"clean": score()}
    print("clean", res["clean"])
    for name, (fn, levels) in CORRUPTIONS.items():
        res[name] = {str(lv): score(fn, lv) for lv in levels}
        print(name, {k: round(v["bal_acc"], 4) for k, v in res[name].items()})
    json.dump(res, open(ROOT / "reports" / "robustness.json", "w"), indent=1)

    fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(14, 2.9), sharey=True)
    for ax, (name, (_, levels)) in zip(axes, CORRUPTIONS.items()):
        xs = ["clean"] + [str(v) for v in levels]
        ba = [res["clean"]["bal_acc"]] + [res[name][str(v)]["bal_acc"] for v in levels]
        rw = [res["clean"]["recall"][1]] + [res[name][str(v)]["recall"][1] for v in levels]
        ri = [res["clean"]["recall"][2]] + [res[name][str(v)]["recall"][2] for v in levels]
        ax.plot(xs, ba, "o-", label="balanced acc.", color="k")
        ax.plot(xs, rw, "s--", label="recall: no mask", color="#d62728", ms=4)
        ax.plot(xs, ri, "^--", label="recall: incorrect", color="#ff7f0e", ms=4)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("test score")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "robustness.png", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
