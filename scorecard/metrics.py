"""Ranking, probability, money and drift."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(y, p) -> float:
    y = np.asarray(y)
    bad = y == 1
    n1, n0 = bad.sum(), (~bad).sum()
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(p)[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def log_loss(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def expected_to_seen(y, p) -> float:
    """1 is right, 2 means twice as many bad loans were expected as came."""
    return float(np.sum(p) / max(np.sum(y), 1e-9))


def ece(y, p, bins: int = 10) -> float:
    """Mean gap between the chance and the share of bad loans, over ten groups of equal size."""
    order = np.argsort(p, kind="stable")
    return float(sum(abs(np.sum(p[g]) - np.sum(y[g])) for g in np.array_split(order, bins)) / len(y))


def approve(p, share: float) -> np.ndarray:
    """The safest `share` of the loans; ties are broken by position, the same way for every model."""
    out = np.zeros(len(p), bool)
    out[np.argsort(p, kind="stable")[: int(round(share * len(p)))]] = True
    return out


def psi(old, new, bins: int = 10) -> float:
    """Population stability index: how far a column moved away from the training loans."""
    if np.asarray(old).dtype.kind in "OUS" or str(getattr(old, "dtype", "")).startswith(("str", "category")):
        levels = sorted(set(old) | set(new))
        a, b = (np.array([np.mean(np.asarray(t) == v) for v in levels]) for t in (old, new))
    else:
        edges = np.unique(np.nanquantile(old, np.linspace(0, 1, bins + 1)[1:-1]))
        a, b = (np.bincount(np.searchsorted(edges, t), minlength=len(edges) + 1) / len(t) for t in (old, new))
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))
