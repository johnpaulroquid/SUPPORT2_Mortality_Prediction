"""Metrics, bootstrap intervals and plotting helpers."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)

from . import config as C


def metrics_at_threshold(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def top_fraction_stats(y, p, frac=0.2):
    """Precision and recall among the `frac` of patients with the highest predicted risk."""
    y = np.asarray(y)
    k = int(round(len(y) * frac))
    idx = np.argsort(-np.asarray(p), kind="stable")[:k]
    return {"precision": y[idx].mean(), "recall": y[idx].sum() / y.sum()}


def evaluate(y, p, thr=0.5):
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p)}
    out.update(metrics_at_threshold(y, p, thr))
    t = top_fraction_stats(y, p, 0.2)
    out["precision_top20"], out["recall_top20"] = t["precision"], t["recall"]
    return out


def bootstrap_ci(y, p, metric=roc_auc_score, n=1000, alpha=0.05, seed=C.SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(metric(y[i], p[i]))
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


def paired_bootstrap_diff(y, p_a, p_b, metric=roc_auc_score, n=1000, seed=C.SEED):
    """95% interval for metric(a) - metric(b) on the same patients."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(metric(y[i], p_a[i]) - metric(y[i], p_b[i]))
    return float(np.mean(d)), tuple(np.quantile(d, [0.025, 0.975]))


def expected_calibration_error(y, p, bins=10):
    """Weighted mean absolute gap between predicted probability and observed rate (equal-width bins)."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece
