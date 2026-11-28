"""Score the original v1 model (models/legacy_mask_detector_2class.h5) on the new test split.

That model is the usual MobileNetV2 tutorial network (224px, 2 classes) trained
with an image-level random split on RMFD-mix/SMFD-style data, so its RMFD/SMFD
numbers are optimistic (it may have seen our test images). FMD was never part
of its training data, so that column is the fair one.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.models import quiet_tf  # noqa: E402

quiet_tf()
import keras  # noqa: E402

from facemask.config import ROOT  # noqa: E402
from facemask.data import load_manifest, make_dataset  # noqa: E402
from facemask.metrics import summarize  # noqa: E402
from sklearn.metrics import recall_score  # noqa: E402

df = load_manifest()
t = df[(df.split == "test") & (df.label != "mask_incorrect")]
model = keras.models.load_model(ROOT / "models" / "legacy_mask_detector_2class.h5", compile=False)
probs = model.predict(make_dataset(t.abspath, None, 224, 64), verbose=0)
pred = probs.argmax(1)  # LabelBinarizer order: with_mask, without_mask

out = {}
for src in ("rmfd", "smfd", "fmd"):
    m = (t.source == src).values
    s = summarize(t.y.values[m], pred[m], labels=(0, 1))
    out[src] = {"acc": s["acc"], "bal_acc": s["balanced_acc"], "n": s["n"],
                "recall_without_mask": s["per_class_recall"].get(1)}
    print(src, out[src])
m = np.ones(len(t), bool)
out["all"] = {"acc": float((pred == t.y.values).mean()),
              "bal_acc": float(recall_score(t.y.values, pred, average="macro"))}
json.dump(out, open(ROOT / "reports" / "legacy_baseline.json", "w"), indent=1)
