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


def test_simulate_design_features_nested_and_reproducible():
    params = np.array([[0.2609, 0.0497, 200.0, 1.0], [0.27, 0.05, 300.0, 1.005]])
    seeds = np.random.SeedSequence(9).spawn(2)
    coherences, counts = [0.0, 0.128], [50, 200]
    features = ds.simulate_design_features(params, coherences, counts, seeds=seeds)
    assert features.shape == (2, 2, 2, len(FEATURE_NAMES)) and features.dtype == np.float32
    again = ds.simulate_design_features(params, coherences, counts, workers=2,
                                        seeds=np.random.SeedSequence(9).spawn(2))
    npt.assert_array_equal(features, again)
    # The 50-trial design is the first 50 trials of the 200-trial one, at each coherence
    child = np.random.SeedSequence(9).spawn(2)[1].spawn(2)[1]
    times, choices = simulate_trials(0.27, 0.05, 1.005, 0.128, 200, ndt=300.0, seed=child)
    npt.assert_allclose(features[1, 1, 0], summary_features(times[:50], choices[:50]), rtol=1e-6)
    npt.assert_allclose(features[1, 1, 1], summary_features(times, choices), rtol=1e-6)
    assert features[0, 1, 1, 0] > features[0, 0, 1, 0]  # accuracy rises with coherence


def test_simulate_design_features_per_sample_settings():
    params = np.tile([0.2609, 0.0497, 200.0, 1.0], (2, 1))
    seeds = lambda: np.random.SeedSequence(4).spawn(2)  # noqa: E731
    features = ds.simulate_design_features(params, [0.128], [300], seeds=seeds(), threshold=np.array([10.0, 18.0]))
    for row, threshold in enumerate((10.0, 18.0)):
        single = ds.simulate_design_features(params, [0.128], [300], seeds=seeds(), threshold=threshold)
        npt.assert_array_equal(features[row], single[row])
    mean_rt = FEATURE_NAMES.index("mean_rt_correct")
    assert features[0, 0, 0, mean_rt] < features[1, 0, 0, mean_rt]  # lower threshold: faster
    with pytest.raises(ValueError):
        ds.simulate_design_features(params, [0.128], [300], seeds=seeds(), threshold=np.array([10.0, 12.0, 14.0]))


def test_simulate_design_features_with_rates():
    params = np.array([[0.2609, 0.0497, 200.0, 1.0], [0.28, 0.05, 300.0, 0.985]])
    seeds = lambda: np.random.SeedSequence(6).spawn(2)  # noqa: E731
    plain = ds.simulate_design_features(params, [0.0, 0.256], [100, 400], seeds=seeds())
    features, rates = ds.simulate_design_features(params, [0.0, 0.256], [100, 400], seeds=seeds(), with_rates=True)
    npt.assert_array_equal(features, plain)  # recording rates does not change the trials
    assert rates.shape == (2, 2, 2, 4) and (rates > 0).all()
    early1, early2, winner, loser = (rates[..., k] for k in range(4))
    assert (winner > 15).all() and (winner > 3 * loser).all()
    assert (early1[:, 1] > early2[:, 1]).all()  # the favoured population is driven harder at 25.6% coherence
    child = np.random.SeedSequence(6).spawn(2)[0].spawn(2)[1]
    _, choices, trial_rates = simulate_trials(0.2609, 0.0497, 1.0, 0.256, 400, ndt=200.0, seed=child, record_rates=True)
    assert rates[0, 1, 1, 2] == pytest.approx(np.nanmean(trial_rates["winner_at_decision"]), rel=1e-6)
