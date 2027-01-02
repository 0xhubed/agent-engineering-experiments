"""Linear probes. Score direction: higher score = more likely an error (label 1).

Logistic-regression scores are standardised by the fitting model's own training rows (rulings R20):
for a model m fitted on rows T, s'(x) = (m.decision_function(x) - mu_T) / sigma_T, with mu_T, sigma_T
the mean and std of m.decision_function over T. This holds for every fold model (its out-of-fold
scores) and for the refit model (`score`), so a threshold taken from pooled out-of-fold dev negatives
lands near its target false-alarm rate on the refit model; raw decision values carry per-fold offsets
(intercept and scale) that dominate the score spread under strong regularisation. AUROC is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import auroc


def dom_fit(X, y) -> np.ndarray:
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    return X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)


def dom_score(w, X) -> np.ndarray:
    return np.asarray(X, dtype=float) @ w


@dataclass
class SelectedProbe:
    layer: int
    C: float
    cv_auroc: float
    oof_scores: np.ndarray  # standardised per fold model (see module docstring)
    model: object  # refit on all rows; raw decision_function, use `score` for standardised scores
    cv_table: dict  # (layer, C) -> mean CV AUROC
    mu: float  # mean of the refit model's decision_function over its training rows
    sigma: float  # std of the same


def _pipe(c: float):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=2000)  # default penalty is l2
    )


def _fit_standardised(c: float, X, y):
    """Fit on (X, y); return the model with the mean/std of its decision_function over X."""
    m = _pipe(c).fit(X, y)
    raw = m.decision_function(X)
    sd = float(raw.std())
    return m, float(raw.mean()), sd if sd > 0 else 1.0  # constant scores: leave the scale alone


def select_lr(features, y, groups, c_grid, folds, seed) -> SelectedProbe:
    y, groups = np.asarray(y), np.asarray(groups)
    any_x = next(iter(features.values()))
    splits = list(
        StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(
            any_x, y, groups
        )
    )
    table: dict = {}
    oof: dict = {}
    for layer in sorted(features):
        X = np.asarray(features[layer])
        for c in sorted(c_grid):
            scores = np.zeros(len(y))
            aucs = []
            for tr, te in splits:
                m, mu, sd = _fit_standardised(c, X[tr], y[tr])
                scores[te] = (m.decision_function(X[te]) - mu) / sd
                aucs.append(auroc(y[te], scores[te]))
            table[(layer, c)] = float(np.mean(aucs))
            oof[(layer, c)] = scores
    best = max(table.values())
    layer, c = min(k for k, v in table.items() if v == best)
    model, mu, sd = _fit_standardised(c, np.asarray(features[layer]), y)
    return SelectedProbe(layer, c, best, oof[(layer, c)], model, table, mu, sd)


def score(sel: SelectedProbe, X) -> np.ndarray:
    """Standardised scores of the refit model: (decision_function(X) - mu) / sigma."""
    return (sel.model.decision_function(np.asarray(X)) - sel.mu) / sel.sigma
