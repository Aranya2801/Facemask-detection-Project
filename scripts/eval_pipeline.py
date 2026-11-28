"""End-to-end evaluation on the FMD test scenes (detector + classifier).

Classifier numbers on curated crops hide the first stage. Here every
annotated face in a held-out FMD scene counts: a face the SSD never finds is a
miss, whatever the classifier would have said.
"""
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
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
from facemask.config import CLASS_TO_IDX, CLASSES, DATA_DIR, ROOT  # noqa: E402
from facemask.data import load_manifest  # noqa: E402
from facemask.faces import Box, FaceDetector, crop_face, match_boxes, to_model_input  # noqa: E402

FMD_LABELS = {"with_mask": "with_mask", "without_mask": "without_mask",
              "mask_weared_incorrect": "mask_incorrect"}
SIZE_BINS = [(0, 24), (24, 48), (48, 96), (96, 10_000)]


def load_scenes(stems):
    root = DATA_DIR / "raw" / "kaggle853" / "data"
    for stem in sorted(stems):
        tree = ET.parse(root / "xml" / f"{stem}.xml")
        img = cv2.imread(str(root / "images" / tree.findtext("filename")))
        gt = []
        for o in tree.findall("object"):
            bb = o.find("bndbox")
            b = Box(*(int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")))
            gt.append((b, CLASS_TO_IDX[FMD_LABELS[o.findtext("name")]]))
        yield stem, img, gt


def main(run="mnv2_ft"):
    df = load_manifest()
    stems = set(df[(df.source == "fmd") & (df.split == "test")].orig)
    clf = MaskClassifier(ROOT / "runs" / run / "model.keras",
                         calibration=ROOT / "models" / "calibration.json")
    scenes = list(load_scenes(stems))

    res = {"n_scenes": len(scenes), "n_faces": sum(len(g) for _, _, g in scenes)}
    for upscale in (1, 2):
        det = FaceDetector(min_score=0.3, min_size=8, input_size=300 * upscale)
        found = defaultdict(lambda: [0, 0])          # class -> [matched, total]
        found_size = defaultdict(lambda: [0, 0])
        e2e_true, e2e_pred = [], []                  # misses get pred = -1
        gt_crop_pred = []
        n_fp = 0
        for stem, img, gt in scenes:
            boxes = det.detect(img)
            pairs = match_boxes([g for g, _ in gt], boxes, thr=0.3)
            matched_pred = {}
            crops = [to_model_input(crop_face(img, boxes[j]), clf.size) for _, j in pairs if j is not None]
            if crops:
                p = clf.predict(np.stack(crops)).argmax(1)
                k = 0
                for i, j in pairs:
                    if j is not None:
                        matched_pred[i] = int(p[k])
                        k += 1
            gtc = np.stack([to_model_input(crop_face(img, g), clf.size) for g, _ in gt])
            gt_crop_pred += clf.predict(gtc).argmax(1).tolist()
            n_fp += len(boxes) - len(matched_pred)
            for i, (g, y) in enumerate(gt):
                hit = i in matched_pred
                found[y][0] += hit
                found[y][1] += 1
                s = min(g.w, g.h)
                bin_ = next(f"{a}-{b}px" for a, b in SIZE_BINS if a <= s < b)
                found_size[bin_][0] += hit
                found_size[bin_][1] += 1
                e2e_true.append(y)
                e2e_pred.append(matched_pred.get(i, -1))

        y, p = np.array(e2e_true), np.array(e2e_pred)
        gp = np.array(gt_crop_pred)
        r = {
            "detector_recall": {CLASSES[k]: v[0] / v[1] for k, v in sorted(found.items())},
            "detector_recall_by_size": {k: (v[0] / v[1], v[1]) for k, v in found_size.items()},
            "false_positive_boxes": n_fp,
            # among faces the detector found: classifier accuracy per class
            "cls_recall_given_detected": {CLASSES[k]: float((p[(y == k) & (p >= 0)] == k).mean())
                                          for k in range(3) if ((y == k) & (p >= 0)).any()},
            # end to end: found AND classified right
            "e2e_recall": {CLASSES[k]: float((p[y == k] == k).mean()) for k in range(3)},
            # classifier on annotated boxes (upper bound if detection were perfect)
            "gt_box_recall": {CLASSES[k]: float((gp[y == k] == k).mean()) for k in range(3)},
        }
        res[f"ssd_input_{300 * upscale}"] = r
        print(upscale, json.dumps(r, indent=1))

    json.dump(res, open(ROOT / "reports" / "pipeline_fmd.json", "w"), indent=1)

    r1, r2 = res["ssd_input_300"], res["ssd_input_600"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    xs = np.arange(3)
    for off, (lab, vals, col) in zip((-0.27, -0.09, 0.09, 0.27), [
            ("classifier on GT boxes", r1["gt_box_recall"], "#9ecae1"),
            ("detector recall (300px)", r1["detector_recall"], "#fdae6b"),
            ("end-to-end (300px)", r1["e2e_recall"], "#e6550d"),
            ("end-to-end (600px)", r2["e2e_recall"], "#31a354")]):
        ax.bar(xs + off, [vals[c] for c in CLASSES], 0.18, label=lab, color=col)
    ax.set_xticks(xs, [c.replace("_", " ") for c in CLASSES])
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(f"FMD test scenes ({res['n_faces']} faces)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "pipeline_fmd.png", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
