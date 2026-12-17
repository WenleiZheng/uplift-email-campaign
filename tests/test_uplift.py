import numpy as np
import pandas as pd
import pytest

from uplift import data, metrics, models
from uplift.synthetic import make_experiment


@pytest.fixture(scope="module")
def experiment():
    X, t, y, tau = make_experiment(n=20000, seed=0)
    half = len(y) // 2
    return (X[:half], t[:half], y[:half]), (X[half:], t[half:], y[half:], tau[half:])


def test_qini_curve_ends_at_the_average_treatment_effect():
    X, t, y, _ = make_experiment(n=5000, seed=1)
    frac, q = metrics.qini_curve(y, t, np.random.default_rng(0).random(len(y)))
    assert frac[0] == 0 and q[0] == 0 and frac[-1] == 1
    assert q[-1] == pytest.approx(y[t == 1].mean() - y[t == 0].mean())


def test_qini_coefficient_ranks_oracle_above_random_above_reversed():
    X, t, y, tau = make_experiment(n=40000, seed=2)
    oracle = metrics.qini_coefficient(y, t, tau)
    random = metrics.qini_coefficient(y, t, np.random.default_rng(0).random(len(y)))
    reversed_ = metrics.qini_coefficient(y, t, -tau)
    assert oracle > 0.01
    assert abs(random) < oracle / 4
    assert reversed_ < -0.01


def test_share_of_effect_matches_the_known_structure():
    # the effect is zero for x2 <= 0 (half the population), so the top half
    # by true uplift holds all of it
    X, t, y, tau = make_experiment(n=200000, seed=3)
    assert metrics.share_of_effect_at(y, t, tau, 0.5) == pytest.approx(1.0, abs=0.1)
    assert metrics.share_of_effect_at(y, t, tau, 1.0) == pytest.approx(1.0)


def test_uplift_by_bin_is_decreasing_for_the_oracle():
    X, t, y, tau = make_experiment(n=100000, seed=4)
    table = metrics.uplift_by_bin(y, t, tau, n_bins=4)
    assert table["n"].sum() == len(y)
    assert table["observed_uplift"].iloc[0] > table["observed_uplift"].iloc[-1] + 0.1
    assert abs(table["observed_uplift"].iloc[-1]) < 0.02


@pytest.mark.parametrize("name", ["S-learner (GBM)", "T-learner (GBM)", "X-learner (GBM)", "DR-learner (GBM)"])
def test_learners_recover_the_true_uplift_ranking(experiment, name):
    (Xtr, ttr, ytr), (Xte, tte, yte, tau) = experiment
    learner = models.default_learners(seed=0)[name].fit(Xtr, ttr, ytr)
    pred = learner.predict(Xte)
    assert pred.shape == (len(Xte),)
    assert np.corrcoef(pred, tau)[0, 1] > 0.6
    assert pred.mean() == pytest.approx(tau.mean(), abs=0.03)
    assert metrics.qini_coefficient(yte, tte, pred) > 0.5 * metrics.qini_coefficient(yte, tte, tau)


def test_bootstrap_qini_is_paired_and_centred(experiment):
    _, (Xte, tte, yte, tau) = experiment
    scores = {"oracle": tau, "noise": np.random.default_rng(0).random(len(tau))}
    boot = metrics.bootstrap_qini(yte, tte, scores, n_boot=200, seed=0)
    assert boot.shape == (200, 2)
    assert boot["oracle"].mean() == pytest.approx(metrics.qini_coefficient(yte, tte, tau), rel=0.25)
    assert (boot["oracle"] > boot["noise"]).mean() > 0.95


def _frame():
    return pd.DataFrame(
        {
            "recency": [1, 5, 9],
            "history": [10.0, 200.0, 50.0],
            "mens": [1, 0, 1],
            "womens": [0, 1, 1],
            "newbie": [0, 1, 0],
            "zip_code": ["Urban", "Rural", "Surburban"],
            "channel": ["Web", "Phone", "Multichannel"],
            "segment": ["Mens E-Mail", "No E-Mail", "Womens E-Mail"],
            "visit": [1, 0, 0],
            "conversion": [0, 0, 0],
            "spend": [0.0, 0.0, 0.0],
        }
    )


def test_features_are_pre_treatment_and_one_hot():
    df = _frame()
    X = data.make_features(df)
    assert X.shape == (3, 11)
    assert not set(X.columns) & {"visit", "conversion", "spend", "segment"}
    assert X[["zip_code_surburban", "zip_code_urban", "zip_code_rural"]].sum(axis=1).tolist() == [1, 1, 1]
    assert data.make_features(df, drop_first=True).shape == (3, 9)


def test_arm_vs_control_keeps_only_two_arms():
    sub, t = data.arm_vs_control(_frame(), "womens")
    assert sub["segment"].tolist() == ["No E-Mail", "Womens E-Mail"]
    assert t.tolist() == [0, 1]


def test_validate_rejects_bad_files():
    df = _frame()
    data.validate(df)
    with pytest.raises(ValueError):
        data.validate(df.drop(columns="history"))
    with pytest.raises(ValueError):
        data.validate(df.assign(visit=[2, 0, 0]))


def test_qini_with_tied_scores_does_not_depend_on_row_order():
    X, t, y, tau = make_experiment(n=20000, seed=5)
    rule = (X[:, 2] > 0).astype(float)
    perm = np.random.default_rng(0).permutation(len(y))
    frac, q = metrics.qini_curve(y, t, rule)
    assert len(frac) == 3  # origin, end of the "1" group, end of the "0" group
    assert metrics.qini_coefficient(y, t, rule) == pytest.approx(metrics.qini_coefficient(y[perm], t[perm], rule[perm]))
    assert metrics.qini_coefficient(y, t, rule) > 0


def test_net_gain_send_all_equals_ate_minus_cost():
    from uplift import metrics
    rng = np.random.default_rng(0)
    n = 200_000
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.10 + 0.05 * t).astype(float)
    g = metrics.net_gain(y, t, np.ones(n, bool), cost=0.03)
    assert abs(g - (0.05 - 0.03)) < 0.005
    assert metrics.net_gain(y, t, np.zeros(n, bool), 0.03) == 0.0
    # when the cost exceeds the effect, sending to nobody beats sending to everyone
    assert metrics.net_gain(y, t, np.ones(n, bool), cost=0.08) < 0
