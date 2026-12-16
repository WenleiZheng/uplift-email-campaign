"""Classical A/B test analysis: validity checks, effect estimates, variance reduction."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class Effect:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float

    def to_dict(self) -> dict:
        return asdict(self)


def _effect(estimate: float, se: float, alpha: float = 0.05) -> Effect:
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * stats.norm.sf(abs(estimate) / se) if se > 0 else float("nan")
    return Effect(float(estimate), float(se), float(estimate - z * se), float(estimate + z * se), float(p))


# ---------------------------------------------------------------- validity

def srm_test(counts, expected_share=None) -> tuple[float, float]:
    """Sample ratio mismatch: chi-square test of arm sizes against the design."""
    counts = np.asarray(counts, dtype=float)
    if expected_share is None:
        expected_share = np.full(len(counts), 1 / len(counts))
    expected = np.asarray(expected_share) * counts.sum()
    chi2, p = stats.chisquare(counts, expected)
    return float(chi2), float(p)


def standardized_mean_difference(x_t, x_c) -> float:
    """Covariate balance. |SMD| < 0.1 is the usual 'balanced' rule of thumb."""
    x_t, x_c = np.asarray(x_t, float), np.asarray(x_c, float)
    pooled = np.sqrt((x_t.var(ddof=1) + x_c.var(ddof=1)) / 2)
    return float((x_t.mean() - x_c.mean()) / pooled) if pooled > 0 else 0.0


# ---------------------------------------------------------------- effects

def diff_in_means(y_t, y_c, alpha: float = 0.05) -> Effect:
    """Difference in means with unequal-variance (Welch) standard error.

    For 0/1 outcomes this is the usual two-proportion z-test with unpooled SE.
    """
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    se = np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c))
    return _effect(y_t.mean() - y_c.mean(), se, alpha)


def bootstrap_diff(y_t, y_c, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the difference in means (for skewed outcomes)."""
    rng = np.random.default_rng(seed)
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        diffs[b] = rng.choice(y_t, len(y_t)).mean() - rng.choice(y_c, len(y_c)).mean()
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def minimum_detectable_effect(sd: float, n_t: int, n_c: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true difference detected with the given power (two-sided test)."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * np.sqrt(1 / n_t + 1 / n_c))


# ---------------------------------------------------------------- variance reduction

def cuped_adjust(y, x) -> tuple[np.ndarray, float]:
    """CUPED: y_adj = y - theta * (x - mean(x)), theta = cov(y, x) / var(x).

    x must be measured before the experiment. theta is estimated on the pooled
    sample, so the adjustment does not bias the difference in means; it cuts
    the variance by a factor (1 - corr(y, x)^2).
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    return y - theta * (x - x.mean()), float(theta)


def regression_adjusted(y, t, X, alpha: float = 0.05) -> Effect:
    """Lin (2013) estimator: OLS of y on treatment, centred covariates and
    their interactions, with HC2 robust standard errors.

    This is CUPED generalised to many covariates. It is consistent for the
    average treatment effect under randomisation, whatever the true outcome
    model is.
    """
    y, t = np.asarray(y, float), np.asarray(t, float)
    Xc = np.asarray(X, float)
    Xc = Xc - Xc.mean(axis=0)
    Z = np.column_stack([np.ones(len(y)), t, Xc, Xc * t[:, None]])
    ztz_inv = np.linalg.inv(Z.T @ Z)
    beta = ztz_inv @ Z.T @ y
    resid = y - Z @ beta
    leverage = np.einsum("ij,jk,ik->i", Z, ztz_inv, Z)
    weights = resid**2 / (1 - leverage)
    cov = ztz_inv @ (Z.T * weights) @ Z @ ztz_inv
    return _effect(beta[1], np.sqrt(cov[1, 1]), alpha)
