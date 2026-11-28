"""Run the detector on an image, a folder, a video file or a webcam.

    python detect.py image photo.jpg --out result.jpg
    python detect.py folder photos/ --out results/ --csv results.csv
    python detect.py video clip.mp4 --out clip_annotated.mp4
    python detect.py webcam --camera 0 --log-dir logs

Webcam keys: q quit, s snapshot, p pause.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from facemask.config import DEFAULT_CLASSIFIER
from facemask.draw import draw
from facemask.models import quiet_tf
from facemask.pipeline import frame_stats

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_detector(args):
    quiet_tf()
    from facemask.pipeline import MaskDetector
    return MaskDetector(args.model, face_score=args.face_score, min_confidence=args.min_conf,
                        face_input=args.face_input)


def run_image(args, det):
    img = cv2.imread(args.src)
    if img is None:
        raise SystemExit(f"cannot read {args.src}")
    dets = det(img)
    print(json.dumps({"stats": frame_stats(dets), "detections": [d.to_dict() for d in dets]},
                     indent=2))
    if args.out:
        cv2.imwrite(args.out, draw(img, dets))
    if args.show:
        cv2.imshow("facemask", draw(img, dets))
        cv2.waitKey(0)


def run_folder(args, det):
    files = sorted(p for p in Path(args.src).rglob("*") if p.suffix.lower() in IMG_EXT)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        dets = det(img)
        s = frame_stats(dets)
        rows.append([str(p), s["total"], s["with_mask"], s["without_mask"],
                     s["mask_incorrect"], s["uncertain"]])
        if out_dir:
            cv2.imwrite(str(out_dir / p.name), draw(img, dets))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "faces", "with_mask", "without_mask", "mask_incorrect", "uncertain"])
            w.writerows(rows)
    tot = [sum(r[i] for r in rows) for i in range(1, 6)]
    print(f"{len(rows)} images, {tot[0]} faces: {tot[1]} mask / {tot[2]} no mask / "
          f"{tot[3]} incorrect / {tot[4]} uncertain")


def run_stream(args, det, source):
    from facemask.alerts import AlertLogger
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {source}")
    writer = None
    if args.out:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    alerts = AlertLogger(args.log_dir, beep=args.beep) if args.log_dir else None
    live = args.mode == "webcam"

    n, t0, fps_ema, paused = 0, time.time(), 0.0, False
    last, vis = [], None
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.time()
            if n % args.every == 0:
                last = det(frame)
                if alerts:
                    alerts(frame, last)
            fps_ema = 0.9 * fps_ema + 0.1 / max(time.time() - t, 1e-6) if n else 0.0
            n += 1
            vis = draw(frame.copy(), last)
            cv2.putText(vis, f"{fps_ema:.1f} fps", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            if writer:
                writer.write(vis)
        if (live or args.show) and vis is not None:
            cv2.imshow("facemask", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("p"):
                paused = not paused
            if k == ord("s"):
                cv2.imwrite(f"snapshot_{int(time.time())}.jpg", vis)
    cap.release()
    if writer:
        writer.release()
    if live or args.show:  # headless OpenCV builds have no GUI functions
        cv2.destroyAllWindows()
    print(f"{n} frames in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["image", "folder", "video", "webcam"])
    ap.add_argument("src", nargs="?", help="image / folder / video path")
    ap.add_argument("--out")
    ap.add_argument("--csv", help="folder mode: per-image summary")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(DEFAULT_CLASSIFIER), help=".keras or .tflite")
    ap.add_argument("--face-score", type=float, default=0.5)
    ap.add_argument("--face-input", type=int, default=300,
                    help="SSD input size; 600 finds far more small faces in crowds")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--every", type=int, default=1, help="classify every Nth frame")
    ap.add_argument("--log-dir", help="write detections.csv / alerts.jsonl here")
    ap.add_argument("--beep", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if args.mode != "webcam" and not args.src:
        ap.error(f"{args.mode} needs a source path")

    det = load_detector(args)
    if args.mode == "image":
        run_image(args, det)
    elif args.mode == "folder":
        run_folder(args, det)
    else:
        run_stream(args, det, args.camera if args.mode == "webcam" else args.src)


if __name__ == "__main__":
    main()
