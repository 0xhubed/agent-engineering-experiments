import numpy as np

from error_probes import metrics, probes


def test_dom_fit_and_score():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 2.0], [6.0, 2.0]])
    y = np.array([0, 0, 1, 1])
    w = probes.dom_fit(X, y)
    np.testing.assert_allclose(w, [4.0, 2.0])
    np.testing.assert_allclose(probes.dom_score(w, X), X @ w)


def _data(seed=0, n=120, d=6):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    groups = np.repeat(np.arange(n // 2), 2)
    return rng, y, groups, n, d


def test_select_lr_finds_signal_layer():
    rng, y, groups, n, d = _data()
    feats = {L: rng.normal(size=(n, d)) for L in (0, 4, 8)}
    feats[4][:, 0] += 3.0 * y
    sel = probes.select_lr(feats, y, groups, [0.01, 1.0], 5, 0)
    assert sel.layer == 4
    assert sel.cv_auroc > 0.9
    assert set(sel.cv_table) == {(L, c) for L in (0, 4, 8) for c in (0.01, 1.0)}
    assert probes.score(sel, feats[4]).shape == (n,)
    assert len(sel.oof_scores) == n


def test_oof_scores_are_out_of_fold():
    rng, y, groups, n, _ = _data(seed=1, n=60)
    X = rng.normal(size=(n, 500))
    sel = probes.select_lr({0: X}, y, groups, [1.0], 5, 0)
    assert metrics.auroc(y, probes.score(sel, X)) > 0.95
    assert metrics.auroc(y, sel.oof_scores) < 0.7


def _signal_data(seed=2):
    rng, y, groups, n, d = _data(seed=seed)
    X = rng.normal(size=(n, d))
    X[:, 0] += 2.0 * y
    return X, y, groups


def test_scores_are_standardised_on_the_refit_training_rows():
    X, y, groups = _signal_data()
    sel = probes.select_lr({0: X}, y, groups, [1.0], 5, 0)
    s = probes.score(sel, X)
    assert abs(s.mean()) < 1e-9 and abs(s.std() - 1.0) < 1e-9
    np.testing.assert_allclose(s, (sel.model.decision_function(X) - sel.mu) / sel.sigma)


def test_oof_scores_are_standardised_by_each_fold_models_training_rows():
    from sklearn.model_selection import StratifiedGroupKFold

    X, y, groups = _signal_data()
    sel = probes.select_lr({0: X}, y, groups, [1.0], 5, 0)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X, y, groups):
        m = probes._pipe(1.0).fit(X[tr], y[tr])
        raw_tr = m.decision_function(X[tr])
        expected = (m.decision_function(X[te]) - raw_tr.mean()) / raw_tr.std()
        np.testing.assert_allclose(sel.oof_scores[te], expected)
