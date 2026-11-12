"""Tests of the recovery network and its data preparation."""
import numpy as np
import numpy.testing as npt
import pytest

torch = pytest.importorskip("torch")

from wwparrecdl import constants as c  # noqa: E402
from wwparrecdl import recovery as r  # noqa: E402
from wwparrecdl.features import FEATURE_NAMES  # noqa: E402


def synthetic_dataset(n=400, seed=0):
    """Features that are noisy linear functions of the parameters, so recovery is easy."""
    rng = np.random.default_rng(seed)
    params = np.column_stack([rng.uniform(*c.PRIORS["jll"], n), rng.uniform(*c.PRIORS["jlr"], n),
                              rng.integers(*c.PRIORS["ndt"], n).astype(float), rng.uniform(*c.PRIORS["beta"], n)])
    unit = (params - params.mean(0)) / params.std(0)
    features = 0.5 + 0.1 * unit @ rng.normal(size=(4, len(FEATURE_NAMES))) + 0.001 * rng.normal(size=(n, 14))
    features[:, FEATURE_NAMES.index("accuracy")] = rng.uniform(0.6, 0.95, n)
    features[:, FEATURE_NAMES.index("nondecision_rate")] = rng.uniform(0, 0.1, n)
    return features, params


def test_prepare_data_filters_and_selects():
    features, params = synthetic_dataset(100)
    features[0, 0] = 1.0  # ceiling accuracy
    features[1, 1] = 0.5  # too many non-decisions
    data = r.prepare_data(features, params, scaling="none")
    assert data.n_kept == 98
    assert data.x_train.shape == (78, 13) and data.x_test.shape == (20, 13)
    assert "nondecision_rate" not in data.feature_names and len(data.feature_names) == 13
    assert data.parameter_names == c.PARAMETER_NAMES
    npt.assert_allclose(data.y_train[:, 2], params[2:80, 2] / r.NDT_SCALE)
    npt.assert_array_equal(data.y_test, data.y_test_raw)


def test_prepare_data_scaling():
    features, params = synthetic_dataset(200)
    both = r.prepare_data(features, params, scaling="both")
    npt.assert_allclose(both.x_train.mean(0), 0, atol=1e-9)
    npt.assert_allclose(both.x_train.std(0), 1)
    npt.assert_allclose(both.y_train.mean(0), 0, atol=1e-9)
    npt.assert_allclose(both.unscale(both.y_test), both.y_test_raw)
    targets = r.prepare_data(features, params, scaling="targets")
    npt.assert_array_equal(targets.x_train, r.prepare_data(features, params, scaling="none").x_train)
    npt.assert_allclose(targets.y_train.std(0), 1)


def test_prepare_data_outputs_subset():
    features, params = synthetic_dataset(100)
    data = r.prepare_data(features, params, outputs=("jlr", "beta"), scaling="none")
    assert data.parameter_names == ("jlr", "beta")
    npt.assert_array_equal(data.y_train, params[:80][:, [1, 3]])


@pytest.mark.parametrize("kwargs", [dict(scaling="zscore"), dict(outputs=("jll", "threshold"))])
def test_prepare_data_rejects_bad_arguments(kwargs):
    features, params = synthetic_dataset(50)
    with pytest.raises(ValueError):
        r.prepare_data(features, params, **kwargs)


def test_prepare_data_rejects_bad_shapes_and_empty_result():
    features, params = synthetic_dataset(50)
    with pytest.raises(ValueError):
        r.prepare_data(features[:, :13], params)
    with pytest.raises(ValueError):
        r.prepare_data(features, params[:, :3])
    features[:, 1] = 0.9
    with pytest.raises(ValueError):
        r.prepare_data(features, params)


def test_network_shapes():
    model = r.PRNet(13, 8, 16, 4, 3)
    assert model(torch.zeros(5, 13)).shape == (5, 3)
    assert r.predict(model, np.zeros((5, 13))).dtype == np.float64


def test_r2_scores():
    rng = np.random.default_rng(0)
    target = rng.normal(size=(200, 2))
    pearson, determination = r.r2_scores(target, target)
    npt.assert_allclose(pearson, 1)
    npt.assert_allclose(determination, 1)
    biased = 2 * target + 1  # perfectly correlated but wrong scale and offset
    pearson, determination = r.r2_scores(biased, target)
    npt.assert_allclose(pearson, 1)
    assert (determination < 0).all()


def test_training_recovers_parameters_and_is_reproducible():
    features, params = synthetic_dataset(400)
    data = r.prepare_data(features, params, scaling="both")
    settings = dict(hidden=(32, 32, 32), lr=1e-3, momentum=0.5, batch_size=25, epochs=40)
    model = r.train_network(data.x_train, data.y_train, seed=0, **settings)
    scores = r.evaluate(model, data)
    assert set(scores) == set(c.PARAMETER_NAMES)
    assert all(score["r2_pearson"] > 0.9 for score in scores.values()), scores
    again = r.train_network(data.x_train, data.y_train, seed=0, **settings)
    npt.assert_array_equal(r.predict(model, data.x_test), r.predict(again, data.x_test))
    other = r.train_network(data.x_train, data.y_train, seed=1, **settings)
    assert not np.array_equal(r.predict(model, data.x_test), r.predict(other, data.x_test))
