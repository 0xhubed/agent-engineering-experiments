"""Detection metrics. Score direction: higher score = more likely an error."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def _nonempty(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        raise ValueError("empty score array")
    return a


def recall_at(pos_scores, t: float) -> float:
    return float(np.mean(_nonempty(pos_scores) >= t))


def fpr_at(neg_scores, t: float) -> float:
    return float(np.mean(_nonempty(neg_scores) >= t))


def threshold_at_fpr(neg_scores, fpr: float) -> float:
    """Smallest distinct negative value t with fpr_at(neg, t) <= fpr.

    If even the maximum negative exceeds the FPR, return the next float above it.
    """
    neg = _nonempty(neg_scores)
    for t in np.unique(neg):
        if np.mean(neg >= t) <= fpr:
            return float(t)
    return float(np.nextafter(neg.max(), np.inf))


def auroc(labels, scores) -> float:
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        raise ValueError("auroc needs both classes")
    return float(roc_auc_score(labels, scores))


def cluster_bootstrap(
    groups,
    stat: Callable[[np.ndarray], float],
    n: int,
    seed: int,
    return_skipped: bool = False,
):
    """Percentile CI (2.5, 97.5) resampling whole groups; stat gets row indices."""
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stats: list[float] = []
    skipped = 0
    for _ in range(n):
        picks = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([rows[i] for i in picks])
        try:
            stats.append(float(stat(idx)))
        except ValueError:
            skipped += 1
    if skipped > 0.01 * n:
        raise ValueError(f"{skipped} of {n} bootstrap resamples skipped (>1%)")
    lo, hi = float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
    return (lo, hi, skipped) if return_skipped else (lo, hi)


def cluster_weights(groups, n: int, seed: int, chunk: int = 500):
    """The resamples of `cluster_bootstrap(groups, ..., n, seed)` as group multiplicities: yields
    [c, n_groups] int arrays (c <= chunk, n rows in all), row b counting how often each group (np.unique
    order) is drawn in resample b. The draws come from the same generator in the same order, so the
    resamples are identical to cluster_bootstrap's."""
    uniq = np.unique(np.asarray(groups))
    g = len(uniq)
    rng = np.random.default_rng(seed)
    done = 0
    while done < n:
        c = min(chunk, n - done)
        picks = rng.integers(0, g, size=(c, g))
        flat = (picks + g * np.arange(c)[:, None]).ravel()
        yield np.bincount(flat, minlength=c * g).reshape(c, g)
        done += c


def _ci(values: np.ndarray, n: int) -> tuple[float | None, float | None, int]:
    """Percentile 95% interval over the defined (non-NaN) resamples; None when more than 1% are undefined
    (cluster_bootstrap's rule, as a value rather than an error)."""
    ok = values[~np.isnan(values)]
    skipped = int(n - ok.size)
    if ok.size == 0 or skipped > 0.01 * n:
        return None, None, skipped
    return float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5)), skipped


def row_intervals(groups, labels, scores, thresholds, n: int, seed: int, chunk: int = 500) -> dict:
    """Clustered-bootstrap 95% intervals, vectorised over resamples, for one set of rows: AUROC and recall
    at each fixed threshold. -> {"auroc": (lo, hi, skipped), "recall": {t: (lo, hi, skipped)}}.

    Same resamples as `cluster_bootstrap(groups, ..., n, seed)` (see `cluster_weights`); a resample
    weights each row by its group's multiplicity, which gives exactly the recall and the AUROC
    (Mann-Whitney, ties count 1/2, as roc_auc_score) of the concatenated resample. Recall is undefined
    in a resample without positives, AUROC in one without both classes."""
    groups, y, s = np.asarray(groups), np.asarray(labels).astype(int), np.asarray(scores, dtype=float)
    thresholds = list(thresholds)
    if not (y == 1).any():
        return {"auroc": (None, None, n), "recall": {t: (None, None, n) for t in thresholds}}
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(s, kind="mergesort")
    ys, inv = y[order], inverse[order]
    _, first, counts = np.unique(s[order], return_index=True, return_counts=True)
    tie = np.repeat(np.arange(len(first)), counts)  # tie group of each sorted row
    pos = np.flatnonzero(ys == 1)
    lo_i, hi_i = first[tie[pos]], first[tie[pos]] + counts[tie[pos]]  # tie block [lo, hi) of each positive
    flags = np.stack([s[order][pos] >= t for t in thresholds], axis=1).astype(float)  # [n_pos, k]
    neg = (ys == 0).astype(float)
    auc, rec = [], []
    for W in cluster_weights(groups, n, seed, chunk):
        Wr = W[:, inv].astype(float)  # [c, N] row weights, sorted order
        C = np.concatenate([np.zeros((len(W), 1)), np.cumsum(Wr * neg, axis=1)], axis=1)
        wp = Wr[:, pos]
        below, upto = C[:, lo_i], C[:, hi_i]
        with np.errstate(invalid="ignore", divide="ignore"):
            auc.append((wp * (below + 0.5 * (upto - below))).sum(1) / (wp.sum(1) * C[:, -1]))
            rec.append((wp @ flags) / wp.sum(1)[:, None])
    auc, rec = np.concatenate(auc), np.concatenate(rec)
    return {"auroc": _ci(auc, n), "recall": {t: _ci(rec[:, j], n) for j, t in enumerate(thresholds)}}


def sign_test_p(k: int, n: int) -> float:
    """Exact two-sided sign test at p=0.5."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / 2**n
    return min(1.0, 2 * tail)
