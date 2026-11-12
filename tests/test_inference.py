"""Tests of posterior estimation on a problem with a known answer."""
import numpy as np
import pytest

pytest.importorskip("sbi")

from wwparrecdl import inference  # noqa: E402

NOISE = 0.05
LOW, HIGH = np.array([0.0, -1.0]), np.array([1.0, 3.0])


def simulate(theta, rng):
    """Data: the first parameter observed with noise, plus a feature that is constant."""
    return np.column_stack([theta[:, 0] + NOISE * rng.standard_normal(len(theta)), np.ones(len(theta))])


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    theta = rng.uniform(LOW, HIGH, (4000, 2))
    posterior = inference.fit_posterior(theta, simulate(theta, rng), LOW, HIGH, seed=1, max_epochs=150)
    test_theta = rng.uniform(LOW + 0.2 * (HIGH - LOW), HIGH - 0.2 * (HIGH - LOW), (300, 2))
    test_x = simulate(test_theta, rng)
    return posterior, test_theta, test_x, posterior.sample(test_x, 500)


def test_samples_shape_and_bounds(fitted):
    posterior, _, _, samples = fitted
    assert samples.shape == (500, 300, 2)
    assert (samples >= LOW).all() and (samples <= HIGH).all()
    assert posterior.n_inputs == 1  # the constant feature was dropped
    assert 1 <= posterior.epochs <= 151


def test_recovers_the_known_posterior(fitted):
    """The observed parameter has a Gaussian posterior with the noise SD; the other keeps its prior."""
    _, test_theta, _, samples = fitted
    prior = np.random.default_rng(9).uniform(LOW, HIGH, (20000, 2))
    metrics = inference.posterior_metrics(samples, test_theta, prior)
    assert metrics["iqr_ratio"][0] == pytest.approx(1.349 * NOISE / 0.5, rel=0.15)
    assert metrics["iqr_ratio"][1] == pytest.approx(1.0, abs=0.1)
    assert 1.349 * NOISE / 0.5 < metrics["sd_ratio"][0] < 0.3  # the SD is inflated by the tails
    # Test values of the first parameter span 0.6, so R^2 = 1 - NOISE^2 / (0.6^2 / 12 + NOISE^2) = 0.92
    assert metrics["r2"][0] == pytest.approx(0.92, abs=0.04) and metrics["r2"][1] < 0.05
    assert metrics["coverage_50"][0] == pytest.approx(0.5, abs=0.12)
    assert metrics["coverage_90"][0] == pytest.approx(0.9, abs=0.08)
    assert abs(np.median(inference.posterior_correlation(samples, 0, 1))) < 0.15


def test_log_prob_is_a_normalised_density(fitted):
    posterior, _, test_x, _ = fitted
    n = 200
    axes = [low + (high - low) * (np.arange(n) + 0.5) / n for low, high in zip(LOW, HIGH)]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 1, 2)
    density = np.exp(posterior.log_prob(lattice, test_x[:1]))
    assert density.shape == (n * n, 1)
    assert density.sum() * np.prod((HIGH - LOW) / n) == pytest.approx(1.0, abs=0.03)
    single = posterior.log_prob(lattice[:3, 0], np.repeat(test_x[:1], 3, axis=0))
    np.testing.assert_allclose(single, np.log(density[:3, 0]), rtol=1e-5)


def test_conditional_iqr(fitted):
    """Knowing the second parameter does not change what is known about the first."""
    posterior, test_theta, test_x, _ = fitted
    first, second = inference.conditional_iqr(posterior, test_theta[:20], test_x[:20], 0, 1, grid=200)
    assert first.shape == second.shape == (20,)
    assert np.median(first) == pytest.approx(1.349 * NOISE, rel=0.15)
    assert np.median(second) == pytest.approx(0.5 * (HIGH[1] - LOW[1]), rel=0.15)


def test_fit_is_reproducible():
    rng = np.random.default_rng(3)
    theta = rng.uniform(LOW, HIGH, (600, 2))
    x = simulate(theta, rng)
    first = inference.fit_posterior(theta, x, LOW, HIGH, seed=5, max_epochs=3)
    second = inference.fit_posterior(theta, x, LOW, HIGH, seed=5, max_epochs=3)
    np.testing.assert_array_equal(first.log_prob(theta[:10], x[:10]), second.log_prob(theta[:10], x[:10]))


@pytest.mark.parametrize("kwargs", [dict(low=[0.0]), dict(high=[0.0, 3.0]), dict(x=np.zeros((5, 2)))])
def test_rejects_bad_arguments(kwargs):
    arguments = dict(theta=np.zeros((10, 2)) + 0.5, x=np.zeros((10, 2)), low=LOW, high=HIGH)
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        inference.fit_posterior(**arguments)
