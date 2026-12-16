"""Synthetic randomised experiment with a known, heterogeneous treatment effect.

Used to check that the learners and the metrics recover a ground truth,
which the real data can never provide.
"""
from __future__ import annotations

import numpy as np


def make_experiment(n: int = 20000, seed: int = 0, effect_scale: float = 0.15):
    """Returns X, t, y, tau where tau is the true uplift of each row.

    Baseline response depends on x0 and x1; the treatment effect depends on
    x2 only (positive for x2 > 0, zero otherwise). x3 and x4 are noise.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    t = rng.integers(0, 2, n)
    base = 1 / (1 + np.exp(-(-1.5 + 0.8 * X[:, 0] - 0.5 * X[:, 1])))
    tau = effect_scale * np.clip(X[:, 2], 0, 2)
    p = np.clip(base + t * tau, 0, 1)
    y = (rng.random(n) < p).astype(int)
    return X, t, y, tau
