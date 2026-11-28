"""Summary figures from reports/*.json (run after evaluate.py)."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.config import DATA_DIR, ROOT  # noqa: E402

REP = ROOT / "reports"
FIG = REP / "figures"
SRC_NAMES = {"rmfd": "RMFD (real part)", "smfd": "SMFD (synthetic)", "fmd": "FMD (in the wild)"}


def dataset_overview():
    m = pd.read_csv(DATA_DIR / "manifest.csv")
    pairs = pd.read_csv(DATA_DIR / "dup_pairs.csv")
    tab = m.groupby(["source", "label"]).size().unstack(fill_value=0)
    tab = tab.loc[["rmfd", "smfd", "fmd"], ["with_mask", "without_mask", "mask_incorrect"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
    left = np.zeros(len(tab))
    for lab, col in zip(tab.columns, ("#2ca02c", "#d62728", "#ff7f0e")):
        axes[0].barh([SRC_NAMES[s] for s in tab.index], tab[lab], left=left, color=col,
                     label=lab.replace("_", " "))
        left += tab[lab].values
    axes[0].set_xlabel("face crops")
    axes[0].legend(fontsize=7)
    axes[0].invert_yaxis()

    si, sj = m.source.values[pairs.i], m.source.values[pairs.j]
    key = pd.Series([" / ".join(sorted((a, b))) for a, b in zip(si, sj)]).value_counts()
    axes[1].bar(key.index, key.values, color="#7f7f7f")
    axes[1].set_title("verified near-duplicate pairs", fontsize=9)
    axes[1].tick_params(axis="x", labelsize=8, rotation=20)
    fig.tight_layout()
    fig.savefig(FIG / "dataset_overview.png", dpi=160)


def leakage(res):
    lp = res["leakage_paired"]
    keys = ["near_dup_in_train", "same_group_no_dup", "unseen_group", "all_common"]
    names = ["near-duplicate\nin train", "same person/scene,\nno duplicate", "unseen\ngroup",
             "all shared\ntest images"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(6.4, 3))
    for off, k, lab, col in ((-0.18, "acc_random_split_model", "trained on random split", "#bdbdbd"),
                             (0.18, "acc_group_split_model", "trained on group split", "#2171b5")):
        v = [lp[s][k] for s in keys]
        ax.bar(x + off, v, 0.36, label=lab, color=col)
    for i, s_ in enumerate(keys):
        ax.text(i, 0.905, f"n={lp[s_]['n']}", ha="center", fontsize=7)
    ax.set_xticks(x, names, fontsize=7)
    ax.set_ylim(0.9, 1.005)
    ax.set_ylabel("accuracy (same images)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "leakage.png", dpi=160)


def cross_dataset(res):
    srcs = ["rmfd", "smfd", "fmd"]
    mat = np.full((3, 3), np.nan)
    for i, a in enumerate(srcs):
        r = res.get(f"x_{a}")
        if not r:
            continue
        for j, b in enumerate(srcs):
            mat[i, j] = r["test"]["rmfd_real" if b == "rmfd" else b]["balanced_acc"]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(mat, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(3), [SRC_NAMES[s] for s in srcs], rotation=15, fontsize=8)
    ax.set_yticks(range(3), [SRC_NAMES[s] for s in srcs], fontsize=8)
    ax.set_xlabel("tested on")
    ax.set_ylabel("trained on")
    ax.set_title("2-class balanced accuracy", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "cross_dataset.png", dpi=160)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.load(open(REP / "results.json"))
    dataset_overview()
    if "leakage_paired" in res:
        leakage(res)
    cross_dataset(res)


if __name__ == "__main__":
    main()
