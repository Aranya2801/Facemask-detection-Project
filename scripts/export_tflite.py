"""Export the classifier to TFLite (fp32 / fp16 / int8) and benchmark on CPU.

    python scripts/export_tflite.py --run mnv2_ft

Reports file size, test balanced accuracy and per-crop latency, plus SSD
latency for a 640x480 frame so the full-pipeline FPS can be estimated.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.models import quiet_tf  # noqa: E402

quiet_tf()
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

from facemask.classifier import MaskClassifier  # noqa: E402
from facemask.config import ROOT  # noqa: E402
from facemask.data import load_manifest  # noqa: E402
from facemask.faces import FaceDetector, to_model_input  # noqa: E402
from sklearn.metrics import recall_score  # noqa: E402


def convert(model, mode, rep_images):
    size = model.input_shape[1]
    # fixed batch of 1 so the int8 graph has static shapes
    inp = keras.Input((size, size, 3), batch_size=1)
    fixed = keras.Model(inp, model(inp))
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    if mode == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([x[None] / 127.5 - 1.0] for x in rep_images)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def latency(fn, x, n=200):
    for _ in range(10):
        fn(x)
    t = time.perf_counter()
    for _ in range(n):
        fn(x)
    return (time.perf_counter() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mnv2_ft")
    ap.add_argument("--extra-runs", nargs="*", default=["mnv2_035_ft", "small_cnn"])
    args = ap.parse_args()

    df = load_manifest()
    t = df[df.split == "test"]
    tr = df[df.split == "train"].sample(300, random_state=0)
    x_test = np.stack([to_model_input(cv2.imread(p), 128) for p in t.abspath])
    rep = np.stack([to_model_input(cv2.imread(p), 128) for p in tr.abspath]).astype(np.float32)

    def bal(clf):
        pred = np.concatenate([clf.logits(x_test[i:i + 128])
                               for i in range(0, len(x_test), 128)]).argmax(1)
        return float(recall_score(t.y.values, pred, average="macro"))

    out = {}
    model_path = ROOT / "runs" / args.run / "model.keras"
    model = keras.models.load_model(model_path, compile=False)
    k = MaskClassifier(model_path, calibration=None)
    keras_size = (ROOT / "models" / "mask_classifier.keras").stat().st_size / 1e6
    out["keras_fp32"] = {"size_mb": keras_size, "bal_acc": bal(k),
                         "ms_per_crop": latency(k.logits, x_test[:1])}
    print("keras", out["keras_fp32"])

    for mode in ("fp32", "fp16", "int8"):
        path = ROOT / "models" / f"mask_classifier_{mode}.tflite"
        path.write_bytes(convert(model, mode, rep))
        c = MaskClassifier(path, calibration=None)
        out[f"tflite_{mode}"] = {"size_mb": path.stat().st_size / 1e6, "bal_acc": bal(c),
                                 "ms_per_crop": latency(c.logits, x_test[:1])}
        print(mode, out[f"tflite_{mode}"])

    for run in args.extra_runs:
        p = ROOT / "runs" / run / "model.keras"
        if p.exists():
            c = MaskClassifier(p, calibration=None)
            m = keras.models.load_model(p, compile=False)
            out[run] = {"params": int(m.count_params()), "ms_per_crop": latency(c.logits, x_test[:1])}
    out[args.run + "_params"] = int(model.count_params())

    det = FaceDetector()
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    out["ssd_ms_per_frame_640x480"] = latency(det.detect, frame, n=100)
    out["cpu_threads"] = tf.config.threading.get_intra_op_parallelism_threads() or "default"
    import os
    out["cpu_count"] = os.cpu_count()
    print(out)
    json.dump(out, open(ROOT / "reports" / "export_benchmark.json", "w"), indent=1)


if __name__ == "__main__":
    main()
