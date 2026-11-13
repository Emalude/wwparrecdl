"""Tests of the summary features."""
import numpy as np
import numpy.testing as npt
import pytest

from wwparrecdl import features as f


def test_names():
    assert len(f.FEATURE_NAMES) == 14
    assert f.FEATURE_NAMES[:4] == ("accuracy", "nondecision_rate", "mean_rt_correct", "mean_rt_error")
    assert f.FEATURE_NAMES[4] == "rt_q10_correct" and f.FEATURE_NAMES[-1] == "rt_q90_error"


def test_known_values():
    times = np.array([100, 200, 300, 400, 500, 600, 2500, 2500])
    choices = np.array([1, 1, 1, 1, 0, 0, -1, -1])
    features = dict(zip(f.FEATURE_NAMES, f.summary_features(times, choices)))
    assert features["accuracy"] == pytest.approx(4 / 6)
    assert features["nondecision_rate"] == pytest.approx(0.25)
    assert features["mean_rt_correct"] == pytest.approx(250 / f.RT_SCALE)
    assert features["mean_rt_error"] == pytest.approx(550 / f.RT_SCALE)
    assert features["rt_q50_correct"] == pytest.approx(250 / f.RT_SCALE)
    assert features["rt_q10_error"] == pytest.approx(510 / f.RT_SCALE)
    assert features["rt_q90_error"] == pytest.approx(590 / f.RT_SCALE)


def test_no_errors_gives_missing_error_features():
    features = dict(zip(f.FEATURE_NAMES, f.summary_features(np.array([300, 400]), np.array([1, 1]))))
    assert features["accuracy"] == 1.0
    assert features["mean_rt_error"] == f.MISSING
    assert all(features[f"rt_q{p}_error"] == f.MISSING for p in f.RT_PERCENTILES)
    assert features["rt_q50_correct"] == pytest.approx(350 / f.RT_SCALE)


def test_no_decisions():
    features = f.summary_features(np.full(10, 2500), np.full(10, -1))
    assert features[1] == 1.0
    npt.assert_array_equal(np.delete(features, 1), f.MISSING)


def test_mostly_nondecisions_drops_quantiles_but_keeps_means():
    choices = np.full(100, -1)
    choices[:3] = 1
    times = np.full(100, 2500)
    times[:3] = [500, 600, 700]
    features = dict(zip(f.FEATURE_NAMES, f.summary_features(times, choices)))
    assert features["mean_rt_correct"] == pytest.approx(600 / f.RT_SCALE)
    assert features["rt_q50_correct"] == f.MISSING


def test_accuracy_and_nondecision_helpers():
    choices = np.array([1, 1, 0, -1])
    assert f.accuracy(choices) == pytest.approx(2 / 3)
    assert f.nondecision_rate(choices) == pytest.approx(0.25)
    assert np.isnan(f.accuracy(np.array([-1, -1])))


def test_dataset_features_matches_rows():
    rng = np.random.default_rng(0)
    times = rng.integers(200, 2000, (5, 50))
    choices = rng.choice([1, 1, 1, 0, -1], (5, 50))
    features = f.dataset_features(times, choices)
    assert features.shape == (5, 14)
    npt.assert_array_equal(features[3], f.summary_features(times[3], choices[3]))


def test_shape_errors():
    with pytest.raises(ValueError):
        f.summary_features(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError):
        f.dataset_features(np.zeros(3), np.zeros(3))


def test_rate_features():
    rates = {
        "pop1_mean_first_100ms": np.array([2.0, 4.0, 6.0]), "pop2_mean_first_100ms": np.array([1.0, 2.0, 3.0]),
        "winner_at_decision": np.array([20.0, np.nan, 24.0]), "loser_at_decision": np.array([1.0, np.nan, 3.0]),
    }
    values = dict(zip(f.RATE_FEATURE_NAMES, f.rate_features(rates, np.array([1, -1, 0]))))
    assert values == {"early_rate_pop1": 4.0, "early_rate_pop2": 2.0, "winner_rate_at_decision": 22.0,
                      "loser_rate_at_decision": 2.0}
    undecided = {name: np.full(3, np.nan) for name in rates}
    npt.assert_array_equal(f.rate_features(undecided, np.full(3, -1)), f.MISSING)
