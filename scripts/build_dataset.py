"""Collect the three public sources into one face-crop dataset + manifest.

    python scripts/fetch_data.sh          # clones the raw sources into data/raw
    python scripts/build_dataset.py       # writes data/faces/* and data/manifest.csv

Sources (see docs/DATASETS.md):
  rmfd  - chandrikadeb7/Face-Mask-Detection, mostly RMFD real masked faces
  smfd  - prajnasb/observations, synthetic masks pasted onto faces
  fmd   - Kaggle "Face Mask Detection" (andrewmvd), 853 scenes with VOC boxes,
          the only source with a mask-worn-incorrectly class
"""
import argparse
import csv
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.config import DATA_DIR  # noqa: E402
from facemask.dedup import (hash_pair, merge_groups, near_duplicate_pairs,  # noqa: E402
                            thumb, verify_pairs)
from facemask.faces import Box, FaceDetector, crop_face  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FMD_LABELS = {"with_mask": "with_mask", "without_mask": "without_mask",
              "mask_weared_incorrect": "mask_incorrect"}
MAX_SIDE = 192  # stored crops; training uses 128


def rmfd_group(name):
    stem = Path(name).stem
    # RMFD files are "<a>_<b>_<person>_<n>"; keep all photos of a person together
    m = re.match(r"^\d+_\d+_([a-z]+)_\d+", stem)
    if m:
        return "rmfd_id_" + m.group(1)
    # augmented copies: "0_0_3 copy 12" -> "0_0_3"
    return "rmfd_" + re.sub(r"( copy.*| \(\d+\))$", "", stem)


def iter_folder_source(root, source, group_fn):
    for label in ("with_mask", "without_mask"):
        for p in sorted((root / label).iterdir()):
            if p.suffix.lower() in IMG_EXT or ".jpg" in p.name.lower():
                yield source, label, p, group_fn(p.name)


def smfd_group(name):
    # "17-with-mask.jpg" is "17.jpg" with a pasted mask: same face, same group
    return "smfd_" + Path(name).stem.split("-")[0]


def maybe_recrop(img, det):
    """Use the detector crop when the image is a wider shot than a face crop."""
    h, w = img.shape[:2]
    if det is None or min(h, w) < 200:
        return img, False
    boxes = det.detect(img)
    if not boxes:
        return img, False
    best = max(boxes, key=lambda b: b.score * b.w * b.h)
    if best.w * best.h > 0.6 * w * h:
        return img, False
    return crop_face(img, best), True


def shrink(img):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DATA_DIR / "raw")
    ap.add_argument("--out", type=Path, default=DATA_DIR)
    ap.add_argument("--min-face", type=int, default=12,
                    help="drop FMD boxes smaller than this (px, shorter side)")
    ap.add_argument("--hash-dist", type=int, default=8)
    ap.add_argument("--min-corr", type=float, default=0.92)
    args = ap.parse_args()

    det = FaceDetector(min_score=0.6)
    rows, hashes, fhashes, thumbs, fthumbs = [], [], [], [], []

    def add(source, label, crop, group, src_name, recropped):
        idx = len(rows)
        rel = Path("faces") / source / label / f"{source}_{idx:05d}.jpg"
        (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
        h, w = crop.shape[:2]
        crop = shrink(crop)
        cv2.imwrite(str(args.out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        a, b = hash_pair(crop)
        hashes.append(a)
        fhashes.append(b)
        thumbs.append(thumb(crop))
        fthumbs.append(thumb(cv2.flip(crop, 1)))
        rows.append(dict(id=idx, path=str(rel), source=source, label=label,
                         base_group=group, orig=src_name, face_w=w, face_h=h,
                         recropped=int(recropped)))

    folder_sources = [
        ("rmfd", args.raw / "chandrika" / "dataset", rmfd_group),
        ("smfd", args.raw / "observations" / "experiements" / "data", smfd_group),
    ]
    for source, root, gfn in folder_sources:
        items = list(iter_folder_source(root, source, gfn))
        for src, label, p, g in tqdm(items, desc=source):
            img = cv2.imread(str(p))
            if img is None:
                continue
            crop, rc = maybe_recrop(img, det)
            add(src, label, crop, g, p.name, rc)

    fmd_root = args.raw / "kaggle853" / "data"
    skipped = Counter()
    for xml in tqdm(sorted((fmd_root / "xml").glob("*.xml")), desc="fmd"):
        tree = ET.parse(xml)
        img = cv2.imread(str(fmd_root / "images" / tree.findtext("filename")))
        if img is None:
            continue
        for obj in tree.findall("object"):
            lab = FMD_LABELS[obj.findtext("name")]
            bb = obj.find("bndbox")
            b = Box(*(int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")))
            if min(b.w, b.h) < args.min_face:
                skipped[lab] += 1
                continue
            add("fmd", lab, crop_face(img, b), "fmd_" + xml.stem, xml.stem, False)

    print("near-duplicate search ...")
    cand = near_duplicate_pairs(hashes, fhashes, max_dist=args.hash_dist)
    pairs = verify_pairs(cand, thumbs, fthumbs, min_corr=args.min_corr)
    print(f"  {len(cand)} hash candidates -> {len(pairs)} verified")
    groups = merge_groups([r["base_group"] for r in rows], pairs)
    for r, g in zip(rows, groups):
        r["group"] = g

    cross = sum(rows[i]["source"] != rows[j]["source"] for i, j in pairs)
    print(f"{len(rows)} crops, {len(pairs)} near-duplicate pairs ({cross} across sources), "
          f"{len(set(groups))} groups; skipped tiny FMD boxes: {dict(skipped)}")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(args.out / "dup_pairs.csv", "w", newline="") as f:
        csv.writer(f).writerows([("i", "j")] + pairs)


if __name__ == "__main__":
    main()
