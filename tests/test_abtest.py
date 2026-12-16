import numpy as np
import pytest
from scipy import stats

from uplift import abtest


def test_srm_accepts_balanced_and_flags_skewed_split():
    assert abtest.srm_test([21307, 21387, 21306])[1] > 0.05
    assert abtest.srm_test([22500, 21387, 20113])[1] < 0.001


def test_smd_is_zero_for_identical_and_one_for_one_sd_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50000)
    assert abtest.standardized_mean_difference(x, x) == 0
    assert abtest.standardized_mean_difference(x + 1, x) == pytest.approx(1.0, abs=0.02)


def test_diff_in_means_matches_welch_t_test():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.3, 1, 4000), rng.normal(0, 2, 5000)
    eff = abtest.diff_in_means(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert eff.estimate == pytest.approx(a.mean() - b.mean())
    assert eff.estimate / eff.se == pytest.approx(ref.statistic)
    assert eff.p_value == pytest.approx(ref.pvalue, rel=0.02)  # normal vs t with ~6000 df


def test_aa_tests_reject_about_five_percent():
    rng = np.random.default_rng(2)
    rejections = [
        abtest.diff_in_means(rng.binomial(1, 0.1, 2000), rng.binomial(1, 0.1, 2000)).p_value < 0.05
        for _ in range(2000)
    ]
    assert 0.035 < np.mean(rejections) < 0.065


def test_holm_known_example():
    adjusted = abtest.holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_mde_shrinks_with_sample_size():
    small = abtest.minimum_detectable_effect(1.0, 1000, 1000)
    large = abtest.minimum_detectable_effect(1.0, 4000, 4000)
    assert large == pytest.approx(small / 2)
    # textbook value: (1.96 + 0.84) * sqrt(2 / 1000)
    assert small == pytest.approx(0.1253, abs=1e-3)


def _experiment(rng, n=4000, effect=0.2, rho=0.8):
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n) + effect * t
    return x, t, y


def test_cuped_keeps_the_estimate_and_cuts_variance_by_rho_squared():
    rng = np.random.default_rng(3)
    x, t, y = _experiment(rng, n=200000)
    y_adj, theta = abtest.cuped_adjust(y, x)
    assert theta == pytest.approx(0.8, abs=0.02)
    raw = abtest.diff_in_means(y[t == 1], y[t == 0])
    adj = abtest.diff_in_means(y_adj[t == 1], y_adj[t == 0])
    assert adj.estimate == pytest.approx(0.2, abs=0.01)
    assert (adj.se / raw.se) ** 2 == pytest.approx(1 - 0.8**2, abs=0.02)


def test_cuped_is_unbiased_over_repeated_experiments():
    rng = np.random.default_rng(4)
    estimates = []
    for _ in range(400):
        x, t, y = _experiment(rng, n=1000)
        y_adj, _ = abtest.cuped_adjust(y, x)
        estimates.append(y_adj[t == 1].mean() - y_adj[t == 0].mean())
    assert np.mean(estimates) == pytest.approx(0.2, abs=0.01)


def test_regression_adjustment_agrees_with_cuped_and_has_valid_coverage():
    rng = np.random.default_rng(5)
    x, t, y = _experiment(rng, n=50000)
    y_adj, _ = abtest.cuped_adjust(y, x)
    cuped = abtest.diff_in_means(y_adj[t == 1], y_adj[t == 0])
    lin = abtest.regression_adjusted(y, t, x[:, None])
    assert lin.estimate == pytest.approx(cuped.estimate, abs=0.002)
    assert lin.se == pytest.approx(cuped.se, rel=0.02)

    covered = []
    for _ in range(400):
        x, t, y = _experiment(rng, n=1000)
        eff = abtest.regression_adjusted(y, t, x[:, None])
        covered.append(eff.ci_low < 0.2 < eff.ci_high)
    assert 0.92 < np.mean(covered) < 0.98


def test_bootstrap_ci_is_close_to_the_analytic_one():
    rng = np.random.default_rng(6)
    a, b = rng.exponential(2.0, 5000), rng.exponential(1.8, 5000)
    eff = abtest.diff_in_means(a, b)
    lo, hi = abtest.bootstrap_diff(a, b, n_boot=1000, seed=0)
    assert lo == pytest.approx(eff.ci_low, abs=0.02)
    assert hi == pytest.approx(eff.ci_high, abs=0.02)
