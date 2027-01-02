import math

import numpy as np
import pytest

from error_probes import metrics


def test_threshold_at_fpr_exact():
    neg = np.arange(100.0)
    t = metrics.threshold_at_fpr(neg, 0.05)
    assert metrics.fpr_at(neg, t) == pytest.approx(0.05)
    assert metrics.fpr_at(neg, t - 1) > 0.05  # next smaller distinct value fails


def test_threshold_ties_and_unreachable_fpr():
    neg = np.array([1.0, 1.0, 1.0, 1.0])
    t = metrics.threshold_at_fpr(neg, 0.05)
    assert t == np.nextafter(1.0, np.inf)
    assert metrics.fpr_at(neg, t) == 0.0


def test_threshold_rejects_empty_negatives():
    with pytest.raises(ValueError):
        metrics.threshold_at_fpr(np.array([]), 0.05)


def test_recall_fpr_empty_and_ties():
    assert metrics.recall_at(np.array([1.0, 2.0, 3.0]), 2.0) == pytest.approx(2 / 3)
    assert metrics.fpr_at(np.array([1.0, 2.0]), 2.0) == 0.5
    with pytest.raises(ValueError):
        metrics.recall_at(np.array([]), 0.0)
    with pytest.raises(ValueError):
        metrics.fpr_at(np.array([]), 0.0)


def test_auroc_rejects_single_class():
    with pytest.raises(ValueError):
        metrics.auroc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]))
    assert metrics.auroc(np.array([0, 1]), np.array([0.1, 0.9])) == 1.0


def test_cluster_bootstrap_keeps_groups_together():
    groups = np.repeat(np.arange(10), 3)

    def stat(idx):
        counts = np.bincount(groups[idx], minlength=10)
        # each group appears 0 or a multiple of 3 times, never split
        assert all(c % 3 == 0 for c in counts)
        return float(len(np.unique(groups[idx])))

    lo, hi = metrics.cluster_bootstrap(groups, stat, 200, 1)
    assert 1 <= lo <= hi <= 10


def test_cluster_bootstrap_deterministic_and_skips():
    groups = np.repeat(np.arange(20), 2)
    y = (groups % 2).astype(int)

    def stat(idx):
        return metrics.auroc(y[idx], groups[idx].astype(float))

    a = metrics.cluster_bootstrap(groups, stat, 100, 3)
    assert a == metrics.cluster_bootstrap(groups, stat, 100, 3)
    assert len(a) == 2

    calls = {"n": 0}

    def flaky(idx):
        calls["n"] += 1
        if calls["n"] % 500 == 0:
            raise ValueError("one class")
        return 1.0

    lo, hi, skipped = metrics.cluster_bootstrap(groups, flaky, 1000, 3, return_skipped=True)
    assert skipped == 2 and lo == hi == 1.0

    def bad(idx):
        raise ValueError("x")

    with pytest.raises(ValueError):
        metrics.cluster_bootstrap(groups, bad, 100, 3)


def test_sign_test_p_known_values():
    expected = 2 * sum(math.comb(30, i) for i in range(6)) / 2**30
    assert metrics.sign_test_p(25, 30) == pytest.approx(expected)
    assert metrics.sign_test_p(25, 30) == pytest.approx(0.000325, abs=1e-6)
    assert metrics.sign_test_p(5, 30) == pytest.approx(expected)
    assert metrics.sign_test_p(15, 30) == 1.0
    assert metrics.sign_test_p(0, 0) == 1.0


# ---------------------------------------------------------------- vectorised row intervals (I4a)

def _data(seed=0, n_groups=40):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"q{i:02d}" for i in range(n_groups)], rng.integers(1, 4, n_groups))
    y = (rng.random(len(groups)) < 0.4).astype(int)
    s = np.round(rng.normal(size=len(groups)) + y, 1)  # rounded: ties inside and across classes
    return groups, y, s


def test_cluster_weights_draw_the_same_resamples_as_cluster_bootstrap():
    groups, y, s = _data()
    seen = []
    metrics.cluster_bootstrap(groups, lambda idx: seen.append(np.sort(idx)) or 0.0, 30, 5)
    uniq, inverse = np.unique(groups, return_inverse=True)
    W = np.concatenate(list(metrics.cluster_weights(groups, 30, 5, chunk=7)))
    assert W.shape == (30, len(uniq))
    for b in range(30):
        rows = np.repeat(np.arange(len(groups)), W[b][inverse])
        np.testing.assert_array_equal(np.sort(rows), seen[b])


def test_row_intervals_match_explicit_resamples():
    from sklearn.metrics import roc_auc_score

    groups, y, s = _data(1)
    thr = [0.5, 1.2]
    got = metrics.row_intervals(groups, y, s, thr, n=200, seed=9)
    rng = np.random.default_rng(9)
    uniq, inverse = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    auc, rec = [], {t: [] for t in thr}
    for _ in range(200):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(uniq), size=len(uniq))])
        yy, ss = y[idx], s[idx]
        if 0 < yy.sum() < len(yy):
            auc.append(roc_auc_score(yy, ss))
        if yy.sum():
            for t in thr:
                rec[t].append(np.mean(ss[yy == 1] >= t))
    lo, hi, skipped = got["auroc"]
    assert (lo, hi) == pytest.approx((np.percentile(auc, 2.5), np.percentile(auc, 97.5)), abs=1e-12)
    assert skipped == 200 - len(auc)
    for t in thr:
        lo, hi, _ = got["recall"][t]
        assert (lo, hi) == pytest.approx((np.percentile(rec[t], 2.5), np.percentile(rec[t], 97.5)), abs=1e-12)


def test_row_intervals_undefined_when_too_many_resamples_lack_a_class():
    groups = np.array(["a", "b", "c", "d", "e"])
    y = np.array([1, 0, 0, 0, 0])  # one positive: ~1 - (4/5)^5 = 67% of resamples have one
    got = metrics.row_intervals(groups, y, np.arange(5.0), [2.0], n=100, seed=0)
    assert got["auroc"][:2] == (None, None) and got["auroc"][2] > 1
    assert got["recall"][2.0][:2] == (None, None)
    none = metrics.row_intervals(groups, np.zeros(5, int), np.arange(5.0), [2.0], n=100, seed=0)
    assert none["auroc"] == (None, None, 100) and none["recall"][2.0] == (None, None, 100)
