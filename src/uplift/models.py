"""Uplift (conditional average treatment effect) meta-learners.

Every learner has fit(X, t, y) and predict(X) -> estimated uplift per row,
where t is the 0/1 treatment flag and y the outcome. They are written out
here, on top of scikit-learn estimators, so each step is explicit.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Factory = Callable[[], object]

# Shallow, heavily regularised trees: the uplift signal is small compared
# with the noise, so flexible models mostly fit noise.
GBM_PARAMS = dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=200, l2_regularization=1.0)


def gbm_classifier(seed: int = 0) -> Factory:
    return lambda: HistGradientBoostingClassifier(random_state=seed, **GBM_PARAMS)


def gbm_regressor(seed: int = 0) -> Factory:
    return lambda: HistGradientBoostingRegressor(random_state=seed, **GBM_PARAMS)


def logistic() -> Factory:
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def _predict(model, X) -> np.ndarray:
    """Expected outcome: probability for classifiers, prediction for regressors."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


class SLearner:
    """One model with the treatment flag as a feature: tau(x) = m(x, 1) - m(x, 0)."""

    def __init__(self, outcome_model: Factory):
        self.outcome_model = outcome_model

    def fit(self, X, t, y):
        self.model_ = self.outcome_model().fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        return _predict(self.model_, np.column_stack([X, ones])) - _predict(self.model_, np.column_stack([X, zeros]))


class TLearner:
    """Two models, one per arm: tau(x) = m1(x) - m0(x)."""

    def __init__(self, outcome_model: Factory):
        self.outcome_model = outcome_model

    def fit(self, X, t, y):
        self.m1_ = self.outcome_model().fit(X[t == 1], y[t == 1])
        self.m0_ = self.outcome_model().fit(X[t == 0], y[t == 0])
        return self

    def predict(self, X):
        return _predict(self.m1_, X) - _predict(self.m0_, X)


class XLearner:
    """Kunzel et al. (2019). Impute individual effects with the other arm's
    model, regress them on X, and blend the two regressions with the
    propensity score."""

    def __init__(self, outcome_model: Factory, effect_model: Factory):
        self.outcome_model = outcome_model
        self.effect_model = effect_model

    def fit(self, X, t, y):
        X1, y1, X0, y0 = X[t == 1], y[t == 1], X[t == 0], y[t == 0]
        m1 = self.outcome_model().fit(X1, y1)
        m0 = self.outcome_model().fit(X0, y0)
        d1 = y1 - _predict(m0, X1)  # treated: observed minus predicted untreated outcome
        d0 = _predict(m1, X0) - y0  # control: predicted treated outcome minus observed
        self.tau1_ = self.effect_model().fit(X1, d1)
        self.tau0_ = self.effect_model().fit(X0, d0)
        self.propensity_ = float(np.mean(t))  # known by design in a randomised experiment
        return self

    def predict(self, X):
        e = self.propensity_
        return e * self.tau0_.predict(X) + (1 - e) * self.tau1_.predict(X)


class DRLearner:
    """Kennedy (2023). Build a doubly robust pseudo-outcome with cross-fitted
    outcome models and the known propensity, then regress it on X."""

    def __init__(self, outcome_model: Factory, effect_model: Factory, n_folds: int = 5, seed: int = 0):
        self.outcome_model = outcome_model
        self.effect_model = effect_model
        self.n_folds = n_folds
        self.seed = seed

    def fit(self, X, t, y):
        e = float(np.mean(t))
        mu1, mu0 = np.empty(len(y)), np.empty(len(y))
        for train, test in KFold(self.n_folds, shuffle=True, random_state=self.seed).split(X):
            Xtr, ttr, ytr = X[train], t[train], y[train]
            mu1[test] = _predict(self.outcome_model().fit(Xtr[ttr == 1], ytr[ttr == 1]), X[test])
            mu0[test] = _predict(self.outcome_model().fit(Xtr[ttr == 0], ytr[ttr == 0]), X[test])
        pseudo = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
        self.model_ = self.effect_model().fit(X, pseudo)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def default_learners(seed: int = 0) -> dict[str, object]:
    clf, reg = gbm_classifier(seed), gbm_regressor(seed)
    return {
        "T-learner (logistic)": TLearner(logistic()),
        "S-learner (GBM)": SLearner(clf),
        "T-learner (GBM)": TLearner(clf),
        "X-learner (GBM)": XLearner(clf, reg),
        "DR-learner (GBM)": DRLearner(clf, reg, seed=seed),
    }
