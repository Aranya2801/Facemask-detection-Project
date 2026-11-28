import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score


def softmax(z, t=1.0):
    z = np.asarray(z, np.float64) / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(probs, y, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    bins = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def nll(probs, y):
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(logits, y, grid=np.linspace(0.5, 5.0, 181)):
    """Temperature scaling (Guo et al. 2017) by grid search on held-out NLL."""
    losses = [nll(softmax(logits, t), y) for t in grid]
    return float(grid[int(np.argmin(losses))])


def summarize(y, pred, labels=(0, 1, 2)):
    present = [lab for lab in labels if (y == lab).any()]
    return {
        "acc": float((y == pred).mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "balanced_acc": float(recall_score(y, pred, labels=present, average="macro",
                                           zero_division=0)),
        "per_class_recall": {int(c): float(recall_score(y == c, pred == c, zero_division=0))
                             for c in present},
        "confusion": confusion_matrix(y, pred, labels=list(labels)).tolist(),
        "n": int(len(y)),
    }


def bootstrap_ci(y, pred, groups, metric, n=1000, seed=0):
    """95% CI resampling whole groups (faces from the same scene/person are
    not independent, so per-image bootstrap would be too narrow)."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == k)[0] for k in range(len(ug))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[k] for k in pick])
        vals.append(metric(y[idx], pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
