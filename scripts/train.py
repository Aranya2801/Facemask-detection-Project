"""Train a mask classifier on the face-crop manifest.

    python scripts/train.py --config configs/main.yaml --name mnv2_ft
    python scripts/train.py --config configs/main.yaml --name leaky --set split_col=split_random

Writes runs/<name>/{model.keras, history.csv, config.json, preds.npz}.
preds.npz holds logits for every val/test crop so evaluation never has to
re-run the network.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.models import quiet_tf  # noqa: E402

quiet_tf()
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

from facemask.config import ROOT  # noqa: E402
from facemask.data import load_manifest, make_dataset  # noqa: E402
from facemask.metrics import summarize  # noqa: E402
from facemask.models import build_mobilenetv2, build_small_cnn  # noqa: E402


def parse_set(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def class_weights(y, mode, n):
    counts = np.bincount(y, minlength=n).astype(float)
    if mode == "none":
        w = np.ones(n)
    elif mode == "inv":
        w = counts.sum() / np.maximum(counts, 1)
    else:
        w = np.sqrt(counts.sum() / np.maximum(counts, 1))
    w = w / (w * counts).sum() * counts.sum()  # mean weight over samples = 1
    return w


class BestOnVal(keras.callbacks.Callback):
    """Keep the weights with the best val balanced accuracy (val loss is
    dominated by the majority class here)."""

    def __init__(self, ds, y, path):
        super().__init__()
        self.ds, self.y, self.path = ds, y, path
        self.best = -1
        self.log = []

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.ds, verbose=0).argmax(1)
        s = summarize(self.y, pred, labels=tuple(range(self.model.output_shape[-1])))
        logs = logs or {}
        logs["val_bal_acc"] = s["balanced_acc"]
        logs["val_macro_f1"] = s["macro_f1"]
        self.log.append(dict(logs))
        flag = ""
        if s["balanced_acc"] > self.best:
            self.best = s["balanced_acc"]
            self.model.save(self.path)
            flag = " *"
        print(f"  val bal_acc {s['balanced_acc']:.4f}  macro_f1 {s['macro_f1']:.4f}{flag}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", nargs="*", help="override config keys, e.g. alpha=0.35")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    cfg.update(parse_set(args.set))
    for k in ("lr_head", "lr_finetune", "weight_decay", "label_smoothing"):
        cfg[k] = float(cfg[k])  # yaml reads "1e-3" as a string
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    keras.utils.set_random_seed(cfg["seed"])

    full = load_manifest()
    df = full[full.source.isin(cfg["sources"])]
    if cfg.get("exclude_shared_groups"):
        # drop crops whose duplicate group spans several sources (RMFD-mix
        # contains most of SMFD), so cross-dataset numbers are not contaminated
        n_src = full.groupby("group").source.nunique()
        df = df[df.group.map(n_src) == 1]
    if cfg["num_classes"] == 2:
        df = df[df.label != "mask_incorrect"]
    split = df[cfg["split_col"]]
    tr, va = df[split == "train"], df[split == "val"]
    # logits for every held-out crop of every source (cross-dataset eval for free)
    ev = full[full[cfg["split_col"]].isin(["val", "test"])]
    n = cfg["num_classes"]
    print(f"train {len(tr)}  val {len(va)}  classes {np.bincount(tr.y, minlength=n).tolist()}")

    size, bs = cfg["img_size"], cfg["batch_size"]
    cw = class_weights(tr.y.values, cfg["class_weight"], n)
    ds_tr = make_dataset(tr.abspath, tr.y, size, bs, augment=cfg.get("augment", True),
                         shuffle=True, sample_weights=cw[tr.y.values], seed=cfg["seed"])
    ds_va = make_dataset(va.abspath, None, size, 128)

    loss = keras.losses.CategoricalCrossentropy(from_logits=True,
                                                label_smoothing=cfg["label_smoothing"])
    ds_tr = ds_tr.map(lambda x, y, w: (x, tf.one_hot(y, n), w))
    best = BestOnVal(ds_va, va.y.values, out / "model.keras")
    t0 = time.time()

    if cfg["model"] == "small_cnn":
        model = build_small_cnn(n, size=64, input_size=size)
        model.compile(keras.optimizers.AdamW(cfg["lr_head"], weight_decay=cfg["weight_decay"]),
                      loss, metrics=["accuracy"])
        model.fit(ds_tr, epochs=cfg["head_epochs"] + cfg["finetune_epochs"], callbacks=[best],
                  verbose=2)
    else:
        model = build_mobilenetv2(n, size, cfg["alpha"], train_from_block=None)
        model.compile(keras.optimizers.AdamW(cfg["lr_head"], weight_decay=cfg["weight_decay"]),
                      loss, metrics=["accuracy"])
        model.fit(ds_tr, epochs=cfg["head_epochs"], callbacks=[best], verbose=2)

        if cfg["finetune_epochs"] > 0 and cfg["train_from_block"] is not None:
            head = model.get_layer("logits").get_weights()
            model = build_mobilenetv2(n, size, cfg["alpha"],
                                      train_from_block=cfg["train_from_block"])
            model.get_layer("logits").set_weights(head)
            steps = cfg["finetune_epochs"] * int(np.ceil(len(tr) / bs))
            sched = keras.optimizers.schedules.CosineDecay(cfg["lr_finetune"], steps)
            model.compile(keras.optimizers.AdamW(sched, weight_decay=cfg["weight_decay"]),
                          loss, metrics=["accuracy"])
            model.fit(ds_tr, epochs=cfg["finetune_epochs"], callbacks=[best], verbose=2)

    train_min = (time.time() - t0) / 60
    import pandas as pd
    pd.DataFrame(best.log).to_csv(out / "history.csv", index=False)

    model = keras.models.load_model(out / "model.keras")
    logits = model.predict(make_dataset(ev.abspath, None, size, 128), verbose=0)
    np.savez(out / "preds.npz", id=ev.id.values, logits=logits)
    cfg.update(train_minutes=round(train_min, 1), params=int(model.count_params()),
               best_val_bal_acc=best.best)
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    print(f"done in {train_min:.1f} min, best val bal_acc {best.best:.4f}")


if __name__ == "__main__":
    main()
