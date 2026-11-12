"""Tests of dataset generation and storage."""
import numpy as np
import numpy.testing as npt
import pytest

from wwparrecdl import constants as c
from wwparrecdl import datasets as ds
from wwparrecdl import simulate_trials
from wwparrecdl.features import FEATURE_NAMES, summary_features


def test_sample_prior_bounds_and_order():
    params = ds.sample_prior(500, np.random.default_rng(0))
    assert params.shape == (500, 4)
    for column, name in enumerate(c.PARAMETER_NAMES):
        low, high = c.PRIORS[name]
        assert params[:, column].min() >= low and params[:, column].max() < high
        assert params[:, column].std() == pytest.approx((high - low) / np.sqrt(12), rel=0.15)


def test_sample_prior_fixed_keeps_other_draws():
    free = ds.sample_prior(20, np.random.default_rng(1))
    fixed = ds.sample_prior(20, np.random.default_rng(1), fixed={"beta": 1.0})
    npt.assert_array_equal(fixed[:, 3], 1.0)
    npt.assert_array_equal(fixed[:, :3], free[:, :3])
    with pytest.raises(ValueError):
        ds.sample_prior(5, np.random.default_rng(1), fixed={"gamma": 1.0})


def test_simulate_features_matches_direct_simulation():
    params = np.array([[0.2609, 0.0497, 150.5, 1.0], [0.27, 0.05, 300.0, 1.01]])
    features = ds.simulate_features(params, 200, 0.15, seeds=[5, 6], threshold=12.0)
    assert features.shape == (2, len(FEATURE_NAMES))
    times, choices = simulate_trials(0.27, 0.05, 1.01, 0.15, 200, ndt=300.0, seed=6, threshold=12.0)
    npt.assert_array_equal(features[1], summary_features(times, choices))


def test_simulate_features_checks_arguments():
    with pytest.raises(ValueError):
        ds.simulate_features(np.zeros((2, 3)), 10, 0.15, seeds=[1, 2])
    with pytest.raises(ValueError):
        ds.simulate_features(np.zeros((2, 4)), 10, 0.15, seeds=[1])


def test_generate_dataset_independent_of_parallelism():
    serial = ds.generate_dataset(12, 100, seed=3, workers=1)
    parallel = ds.generate_dataset(12, 100, seed=3, workers=4)
    npt.assert_array_equal(serial["parameters"], parallel["parameters"])
    npt.assert_array_equal(serial["features"], parallel["features"])
    other = ds.generate_dataset(12, 100, seed=4)
    assert not np.array_equal(serial["features"], other["features"])
    assert not np.array_equal(serial["parameters"], other["parameters"])


def test_generate_dataset_samples_use_independent_streams():
    """Two samples with identical parameters must still get different trials."""
    dataset = ds.generate_dataset(3, 200, seed=5, fixed={"jll": 0.26, "jlr": 0.05, "ndt": 0.0, "beta": 1.0})
    assert len(np.unique(dataset["features"], axis=0)) == 3


def test_save_and_load_roundtrip(tmp_path):
    dataset = ds.generate_dataset(4, 50, 0.1, seed=1, fixed={"jll": 0.26}, threshold=12.0)
    path = tmp_path / "nested" / "data.npz"
    ds.save_dataset(path, dataset)
    loaded = ds.load_dataset(path)
    npt.assert_array_equal(loaded["parameters"], dataset["parameters"])
    npt.assert_array_equal(loaded["features"], dataset["features"])
    assert tuple(loaded["feature_names"]) == FEATURE_NAMES
    assert float(loaded["threshold"]) == 12.0 and float(loaded["coherence"]) == 0.1
    assert list(loaded["fixed"]) == ["jll=0.26"]


def test_load_rejects_incomplete_file(tmp_path):
    np.savez(tmp_path / "bad.npz", features=np.zeros((2, 14)))
    with pytest.raises(KeyError):
        ds.load_dataset(tmp_path / "bad.npz")
