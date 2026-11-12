"""Tests of the pure-Python reference trial, including exact agreement with the fast simulator."""
import numpy as np
import numpy.testing as npt
import pytest

from wwparrecdl import constants as c
from wwparrecdl import resting_state, simulate_trials
from wwparrecdl.reference import simulate_trial
from wwparrecdl.theory import noise_sd, threshold_gating


@pytest.mark.parametrize("settings", [
    dict(),
    dict(coherence=0.0, beta=1.01),
    dict(coherence=-0.3, jll=0.28, jlr=0.1, ndt=250.0),
    dict(threshold=10.0, dt=0.5, max_time=900.0),
    dict(s0=0.2, sigma_noise=0.03, i0=0.329),
    dict(s0=0.6),
])
def test_identical_to_fast_simulator(settings):
    """Same operations, same random stream: times and choices agree exactly."""
    kwargs = dict(jll=c.REFERENCE_JLL, jlr=c.REFERENCE_JLR, beta=c.REFERENCE_BETA, coherence=0.15)
    kwargs.update(settings)
    rng = np.random.default_rng(5)
    reference = [simulate_trial(rng=rng, **kwargs) for _ in range(25)]
    times, choices = simulate_trials(n_trials=25, seed=5, **kwargs)
    npt.assert_array_equal(times, [time for time, _ in reference])
    npt.assert_array_equal(choices, [choice for _, choice in reference])


def test_trajectory():
    time, choice, trajectory = simulate_trial(coherence=0.5, rng=3, return_trajectory=True)
    assert choice == 1
    assert set(trajectory) == {"t", "s1", "s2", "r1", "r2", "noise1", "noise2"}
    assert all(len(values) == len(trajectory["t"]) for values in trajectory.values())
    assert trajectory["t"][0] == 0.0 and trajectory["t"][-1] == time
    assert trajectory["s1"][0] == trajectory["s2"][0] == resting_state(c.REFERENCE_JLL, c.REFERENCE_JLR, 1.0)
    assert trajectory["s1"][-1] >= threshold_gating() > trajectory["s1"][-2]
    assert trajectory["s2"].max() < threshold_gating()
    assert np.isfinite(trajectory["r1"][:-1]).all() and np.isnan(trajectory["r1"][-1])


def test_undecided_trial():
    time, choice, trajectory = simulate_trial(beta=0.9, rng=4, return_trajectory=True)
    assert (time, choice) == (c.MAX_TIME, -1)
    assert len(trajectory["s1"]) == int(c.MAX_TIME / c.DT) + 1


def test_noise_is_stationary_ornstein_uhlenbeck():
    """SD sigma/sqrt(2) from the first sample on, with correlation exp(-dt/tau) between steps."""
    for dt in (1.0, 0.25):
        _, _, trajectory = simulate_trial(beta=0.9, dt=dt, rng=6, return_trajectory=True)
        noise = np.concatenate([trajectory["noise1"], trajectory["noise2"]])
        assert noise.std() == pytest.approx(noise_sd(), rel=0.05)
        assert abs(noise.mean()) < 0.1 * noise_sd()
        lag1 = np.corrcoef(trajectory["noise1"][:-1], trajectory["noise1"][1:])[0, 1]
        assert lag1 == pytest.approx(np.exp(-dt / c.TAU_NOISE), abs=0.03)
    starts = [simulate_trial(rng=seed, max_time=1.0, return_trajectory=True)[2]["noise1"][0] for seed in range(400)]
    assert np.std(starts) == pytest.approx(noise_sd(), rel=0.1)
