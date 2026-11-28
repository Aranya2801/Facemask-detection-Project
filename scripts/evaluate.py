"""Turn runs/*/preds.npz into metrics, CIs, calibration numbers and figures.

    python scripts/evaluate.py                 # all runs -> reports/results.json
    python scripts/evaluate.py --main mnv2_ft  # also writes calibration figures + models/calibration.json
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.config import CLASSES, ROOT  # noqa: E402
from facemask.data import load_manifest  # noqa: E402
from facemask.metrics import (bootstrap_ci, ece, fit_temperature, nll, softmax,  # noqa: E402
                              summarize)
from sklearn.metrics import f1_score, recall_score  # noqa: E402

FIG = ROOT / "reports" / "figures"


def bal_acc(y, p):
    return recall_score(y, p, average="macro", labels=np.unique(y), zero_division=0)


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)


def load_run(name, df):
    cfg = json.load(open(ROOT / "runs" / name / "config.json"))
    z = np.load(ROOT / "runs" / name / "preds.npz")
    d = df.set_index("id").loc[z["id"]].reset_index()
    d["split_used"] = d[cfg["split_col"]]
    return cfg, d, z["logits"]


def eval_subset(y, logits, groups, n_cls, T=1.0):
    p = softmax(logits, T)
    pred = p.argmax(1)
    s = summarize(y, pred, labels=tuple(range(n_cls)))
    s["bal_acc_ci"] = bootstrap_ci(y, pred, groups, bal_acc)
    s["macro_f1_ci"] = bootstrap_ci(y, pred, groups, macro_f1)
    s["ece"] = ece(p, y)
    s["nll"] = nll(p, y)
    return s


def evaluate(name, df):
    cfg, d, logits = load_run(name, df)
    n_cls = logits.shape[1]
    if n_cls == 2:  # 2-class models are only scored on 2-class labels
        keep = d.y.values < 2
        d, logits = d[keep].reset_index(drop=True), logits[keep]
    val = (d.split_used == "val").values
    test = (d.split_used == "test").values
    in_domain = d.source.isin(cfg["sources"]).values
    T = fit_temperature(logits[val & in_domain], d.y.values[val & in_domain])

    res = {"config": cfg, "temperature": T, "test": {}}
    subsets = {"all_in_domain": test & in_domain}
    for src in ("rmfd", "smfd", "fmd"):
        subsets[src] = test & (d.source == src).values
    # RMFD-mix without the crops it shares with SMFD = its real photos only
    n_src = df.groupby("group").source.nunique()
    subsets["rmfd_real"] = subsets["rmfd"] & (d.group.map(n_src) == 1).values
    for k, m in subsets.items():
        if m.sum() == 0:
            continue
        res["test"][k] = eval_subset(d.y.values[m], logits[m], d.group.values[m], n_cls)
        res["test"][k]["ece_after_T"] = ece(softmax(logits[m], T), d.y.values[m])
        res["test"][k]["nll_after_T"] = nll(softmax(logits[m], T), d.y.values[m])
    return res, d, logits, T


def tune_incorrect_bias(logits_val, y_val, grid=np.linspace(-4, 2, 61)):
    """Shift the mask_incorrect logit to maximise val macro-F1. Class weighting
    buys recall on the rare class at the cost of precision; this picks an
    operating point instead of retraining."""
    scores = []
    for b in grid:
        z = logits_val.copy()
        z[:, 2] += b
        scores.append(macro_f1(y_val, z.argmax(1)))
    return float(grid[int(np.argmax(scores))])


def leakage_breakdown(df):
    """Accuracy of the random-split model on test crops that do / don't have a
    near-duplicate or same-identity crop in its training set."""
    cfg, d, logits = load_run("mnv2_ft_leaky", df)
    train_groups = set(df.group[df.split_random == "train"])
    t = d[d.split_used == "test"].copy()
    lt = logits[(d.split_used == "test").values]
    t["pred"] = lt.argmax(1)
    t["seen"] = t.group.isin(train_groups)
    out = {}
    for k, m in (("all", np.ones(len(t), bool)), ("seen_group", t.seen.values),
                 ("unseen_group", ~t.seen.values)):
        out[k] = {"n": int(m.sum()), "acc": float((t.y.values[m] == t.pred.values[m]).mean()),
                  "bal_acc": float(bal_acc(t.y.values[m], t.pred.values[m]))}
    return out


def leakage_paired(df):
    """Fairer leakage test: both models on the same images (test under both
    splits), split by whether the random-split model trained on a verified
    near-duplicate / same group of that image."""
    pairs = np.loadtxt(ROOT / "data" / "dup_pairs.csv", delimiter=",", skiprows=1, dtype=int)
    d = df.set_index("id")

    def preds(run):
        z = np.load(ROOT / "runs" / run / "preds.npz")
        return dict(zip(z["id"], z["logits"].argmax(1)))

    pg, pl = preds("mnv2_ft"), preds("mnv2_ft_leaky")
    both = d.index[(d.split == "test") & (d.split_random == "test")]
    tr = set(d.index[d.split_random == "train"])
    dup = {j for i, j in pairs if i in tr} | {i for i, j in pairs if j in tr}
    seen_groups = set(d.group[d.split_random == "train"])
    subsets = {
        "all_common": [True] * len(both),
        "near_dup_in_train": [i in dup for i in both],
        "same_group_no_dup": [i not in dup and d.group[i] in seen_groups for i in both],
        "unseen_group": [d.group[i] not in seen_groups for i in both],
    }
    out = {}
    for k, m in subsets.items():
        ids = both[np.array(m, bool)]
        y = d.y[ids].values
        out[k] = {"n": int(len(ids)),
                  "acc_group_split_model": float(np.mean([pg[i] for i in ids] == y)),
                  "acc_random_split_model": float(np.mean([pl[i] for i in ids] == y))}
    return out


def reliability(p_before, p_after, y, path):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    bins = np.linspace(0, 1, 11)
    for p, lab, c in ((p_before, "raw", "#d62728"), (p_after, "temp. scaled", "#1f77b4")):
        conf, cor = p.max(1), p.argmax(1) == y
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean())
                ys.append(cor[m].mean())
        ax.plot(xs, ys, "o-", label=f"{lab} (ECE {ece(p, y):.3f})", color=c, ms=4)
    hist = np.histogram(p_after.max(1), bins)[0]
    ax.bar(bins[:-1] + 0.05, hist / hist.sum() * 0.3, 0.09, color="gray", alpha=0.25,
           label="share of predictions (x0.3)")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Reliability, test set")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def confusion_fig(cm, labels, path, title):
    cm = np.asarray(cm, float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.3, 3.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=20, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="mnv2_ft")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_manifest()

    results = {}
    for run in sorted(p.parent.name for p in (ROOT / "runs").glob("*/preds.npz")):
        res, d, logits, T = evaluate(run, df)
        results[run] = res
        t = res["test"]["all_in_domain"]
        print(f"{run:20s} acc {t['acc']:.4f}  bal_acc {t['balanced_acc']:.4f} "
              f"[{t['bal_acc_ci'][0]:.3f},{t['bal_acc_ci'][1]:.3f}]  macroF1 {t['macro_f1']:.4f}"
              f"  ECE {t['ece']:.3f}->{t['ece_after_T']:.3f} (T={T:.2f})")

        if run == args.main:
            vm = ((d.split_used == "val") & d.source.isin(res["config"]["sources"])).values
            tm = ((d.split_used == "test") & d.source.isin(res["config"]["sources"])).values
            b = tune_incorrect_bias(logits[vm], d.y.values[vm])
            z = logits[tm].copy()
            z[:, 2] += b
            res["bias_tuned"] = {"bias": b, **eval_subset(d.y.values[tm], z, d.group.values[tm], 3)}
            fm = tm & (d.source == "fmd").values
            zf = logits[fm].copy()
            zf[:, 2] += b
            res["bias_tuned_fmd"] = eval_subset(d.y.values[fm], zf, d.group.values[fm], 3)
            bt = res["bias_tuned"]
            print(f"  incorrect-logit bias {b:+.2f}: bal_acc {bt['balanced_acc']:.4f} "
                  f"macroF1 {bt['macro_f1']:.4f} recall {bt['per_class_recall']}")
            json.dump({"temperature": T, "incorrect_bias": b, "fit_on": "val split", "run": run},
                      open(ROOT / "models" / "calibration.json", "w"), indent=2)
            m = ((d.split_used == "test") & d.source.isin(res["config"]["sources"])).values
            reliability(softmax(logits[m]), softmax(logits[m], T), d.y.values[m],
                        FIG / "reliability.png")
            confusion_fig(res["test"]["all_in_domain"]["confusion"], CLASSES,
                          FIG / "confusion_all.png", "Test, all sources")
            confusion_fig(res["test"]["fmd"]["confusion"], CLASSES,
                          FIG / "confusion_fmd.png", "Test, FMD (in-the-wild)")

    if "mnv2_ft_leaky" in results:
        results["leakage_breakdown"] = leakage_breakdown(df)
        results["leakage_paired"] = leakage_paired(df)
        print("paired:", results["leakage_paired"])
        print("leaky model on its own test:", results["leakage_breakdown"])

    json.dump(results, open(ROOT / "reports" / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
