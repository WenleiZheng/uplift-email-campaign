"""Evaluation of uplift scores on a randomised hold-out set.

Individual treatment effects are never observed, so a model is judged by
ranking customers by predicted uplift and measuring the real treatment
effect inside the top-ranked group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def qini_curve(y, t, score) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve (Radcliffe, 2007).

    Sort customers by score, highest first. After the top k customers:
        q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)
    i.e. outcomes among the treated minus what the same number of controls
    would have produced. q is divided by the total number of treated
    customers, so the end point q(1) equals the average treatment effect.

    Returns (fraction of population targeted, incremental outcome per treated
    customer), both starting at 0, with one point per distinct score value.
    """
    y, t, score = np.asarray(y, float), np.asarray(t, int), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * (1 - t))
    q = y_t - np.divide(y_c * n_t, n_c, out=np.zeros_like(y_c), where=n_c > 0)
    frac = np.arange(1, len(y) + 1) / len(y)
    # Customers with the same score cannot be ordered, so keep one point per
    # group of ties (its last row); the curve is linear in between. Without
    # this a rule-based 0/1 score would depend on the row order of the file.
    last_of_tie = np.append(np.diff(score[order]) != 0, True)
    return np.concatenate([[0.0], frac[last_of_tie]]), np.concatenate([[0.0], q[last_of_tie] / t.sum()])


def qini_coefficient(y, t, score) -> float:
    """Area between the Qini curve and the straight line of random targeting.

    0 means no better than random; positive means the ranking concentrates
    the effect in the customers it puts first.
    """
    frac, q = qini_curve(y, t, score)
    return float(np.trapezoid(q, frac) - q[-1] / 2)


def share_of_effect_at(y, t, score, fraction: float) -> float:
    """Share of the total incremental outcome obtained by treating only the
    top `fraction` of customers. Random targeting gives `fraction`."""
    frac, q = qini_curve(y, t, score)
    return float(np.interp(fraction, frac, q) / q[-1])


def uplift_by_bin(y, t, score, n_bins: int = 5) -> pd.DataFrame:
    """Observed effect (difference in means) inside bins of predicted uplift.
    Bin 1 holds the customers with the highest predicted uplift."""
    y, t, score = np.asarray(y, float), np.asarray(t, int), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins), start=1):
        yt, yc = y[idx][t[idx] == 1], y[idx][t[idx] == 0]
        se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
        rows.append(
            {
                "bin": i,
                "n": len(idx),
                "predicted_uplift": score[idx].mean(),
                "observed_uplift": yt.mean() - yc.mean(),
                "se": se,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_qini(y, t, scores: dict[str, np.ndarray], n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Percentile bootstrap of the Qini coefficient on the hold-out set.

    The same resampled rows are used for every model, so the columns can be
    compared pairwise. Only hold-out sampling noise is captured, not the
    noise from refitting the model.
    """
    rng = np.random.default_rng(seed)
    y, t = np.asarray(y, float), np.asarray(t, int)
    out = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for name, s in scores.items():
            out[name][b] = qini_coefficient(y[idx], t[idx], s[idx])
    return pd.DataFrame(out)
