"""Tests of the Cython simulator."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.testing as npt
import pytest

from wwparrecdl import RATE_NAMES, resting_state, simulate_trials
from wwparrecdl import constants as c
from wwparrecdl import theory as th

REF = dict(jll=c.REFERENCE_JLL, jlr=c.REFERENCE_JLR, beta=c.REFERENCE_BETA)


def test_output_shapes_and_coding():
    times, choices = simulate_trials(coherence=0.0, n_trials=300, seed=1, **REF)
    assert times.shape == choices.shape == (300,)
    assert times.dtype == np.float64 and choices.dtype == np.int64
    assert set(np.unique(choices)) == {-1, 0, 1}
    npt.assert_array_equal(times[choices == -1], c.MAX_TIME)
    decided = times[choices != -1]
    assert (decided >= c.DT).all() and (decided <= c.MAX_TIME).all()
    npt.assert_array_equal(decided, np.round(decided))  # multiples of the 1 ms step


def test_seed_reproducible():
    first = simulate_trials(coherence=0.15, n_trials=100, seed=42, **REF)
    second = simulate_trials(coherence=0.15, n_trials=100, seed=42, **REF)
    other = simulate_trials(coherence=0.15, n_trials=100, seed=43, **REF)
    npt.assert_array_equal(first[0], second[0])
    npt.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[0], other[0])


def test_seed_accepts_seed_sequence_and_generator():
    sequence = np.random.SeedSequence(7)
    from_sequence = simulate_trials(coherence=0.15, n_trials=50, seed=sequence, **REF)
    from_int = simulate_trials(coherence=0.15, n_trials=50, seed=7, **REF)
    npt.assert_array_equal(from_sequence[0], from_int[0])
    # A Generator's stream continues across calls: two calls of 25 equal one call of 50
    rng = np.random.default_rng(7)
    halves = [simulate_trials(coherence=0.15, n_trials=25, seed=rng, **REF)[0] for _ in range(2)]
    npt.assert_array_equal(np.concatenate(halves), from_int[0])


def test_random_stream_is_platform_independent():
    """Golden values: the PCG64 stream is the same everywhere. A different C math library
    could shift a crossing by one step, hence the tolerance of one step."""
    times, choices = simulate_trials(coherence=0.15, n_trials=5, seed=2026, **REF)
    npt.assert_array_equal(choices, GOLDEN_CHOICES)
    npt.assert_allclose(times, GOLDEN_TIMES, atol=c.DT)


GOLDEN_TIMES = [1226.0, 855.0, 2500.0, 1035.0, 1138.0]
GOLDEN_CHOICES = [1, 1, -1, 1, 1]


def test_threads_give_the_same_results_as_serial_calls():
    """No global random state: concurrent calls do not interfere."""
    seeds = list(range(8))
    serial = [simulate_trials(coherence=0.1, n_trials=300, seed=s, **REF)[0] for s in seeds]
    with ThreadPoolExecutor(4) as pool:
        threaded = list(pool.map(lambda s: simulate_trials(coherence=0.1, n_trials=300, seed=s, **REF)[0], seeds))
    for a, b in zip(serial, threaded):
        npt.assert_array_equal(a, b)


def test_threshold_is_reached():
    """Regression: the threshold was once uninitialised and no trial reached it."""
    _, choices = simulate_trials(coherence=0.15, n_trials=300, seed=3, **REF)
    assert (choices != -1).mean() > 0.9


def test_higher_threshold_is_slower():
    t10, c10 = simulate_trials(coherence=0.15, n_trials=300, threshold=10.0, seed=4, **REF)
    t15, c15 = simulate_trials(coherence=0.15, n_trials=300, threshold=15.0, seed=4, **REF)
    assert np.median(t10[c10 != -1]) < np.median(t15[c15 != -1])


def test_coherence_raises_accuracy():
    _, c0 = simulate_trials(coherence=0.0, n_trials=2000, seed=5, **REF)
    _, c50 = simulate_trials(coherence=0.5, n_trials=500, seed=6, **REF)
    assert abs((c0[c0 != -1] == 1).mean() - 0.5) < 0.05
    assert (c50[c50 != -1] == 1).mean() > 0.95


def test_negative_coherence_favours_population_2():
    _, choices = simulate_trials(coherence=-0.5, n_trials=300, seed=6, **REF)
    assert (choices[choices != -1] == 0).mean() > 0.95


def test_beta_speeds_decisions():
    slow, cs = simulate_trials(c.REFERENCE_JLL, c.REFERENCE_JLR, 0.99, 0.15, 500, seed=9)
    fast, cf = simulate_trials(c.REFERENCE_JLL, c.REFERENCE_JLR, 1.01, 0.15, 500, seed=9)
    assert np.median(fast[cf != -1]) < np.median(slow[cs != -1])


def test_ndt_added_to_decided_trials_only():
    settings = dict(coherence=0.05, n_trials=300, seed=7, **REF)
    t0, c0 = simulate_trials(**settings)
    t1, c1 = simulate_trials(ndt=312.5, **settings)
    npt.assert_array_equal(c0, c1)
    assert (c1 == -1).any() and (c1 != -1).any()
    npt.assert_array_equal(t1[c1 != -1], t0[c0 != -1] + 312.5)
    npt.assert_array_equal(t1[c1 == -1], c.MAX_TIME)


def test_default_i0_and_noise_follow_constants():
    default = simulate_trials(coherence=0.15, n_trials=100, seed=10, **REF)
    explicit = simulate_trials(coherence=0.15, n_trials=100, seed=10, i0=c.I0,
                               sigma_noise=c.I0 / c.NOISE_RATIO, **REF)
    for x, y in zip(default, explicit):
        npt.assert_array_equal(x, y)


def test_noiseless_trials_are_identical_and_correct():
    times, choices = simulate_trials(coherence=0.2, n_trials=20, sigma_noise=0.0, seed=11, **REF)
    assert (choices == 1).all()
    assert len(np.unique(times)) == 1


def test_resting_state_matches_theory():
    for jll, jlr, beta in [(0.2609, 0.0497, 1.0), (0.25, 0.2, 0.95), (0.30, 0.0497, 0.97)]:
        expected = th.symmetric_fixed_points(jll, beta, c.I0, jlr, stimulus_current=0.0)[0]
        assert resting_state(jll, jlr, beta) == pytest.approx(expected, abs=1e-10)
    assert resting_state(0.2609, 0.0497, 1.0, i0=0.329) > resting_state(0.2609, 0.0497, 1.0)


def test_trials_start_from_resting_state():
    """Without noise or stimulus asymmetry the state stays at rest only if it starts there."""
    rest = resting_state(**REF)
    _, _, rates = simulate_trials(coherence=0.0, n_trials=1, sigma_noise=0.0, seed=1, record_rates=True, **REF)
    stimulus_current = c.J_EXT * c.MU0
    first_step_rate = th.rate((c.REFERENCE_JLL - c.REFERENCE_JLR) * rest + c.I0 + stimulus_current)
    # the mean rate over the first 100 ms starts at the rate produced by the resting state
    assert rates["pop1_mean_first_100ms"][0] > first_step_rate
    _, _, one_step = simulate_trials(coherence=0.0, n_trials=1, sigma_noise=0.0, seed=1, record_rates=True,
                                     max_time=1.0, **REF)
    assert one_step["pop1_mean_first_100ms"][0] == pytest.approx(first_step_rate, rel=1e-12)


def test_explicit_starting_state():
    default = simulate_trials(coherence=0.15, n_trials=200, seed=1, **REF)[0]
    at_rest = simulate_trials(coherence=0.15, n_trials=200, seed=1, s0=resting_state(**REF), **REF)[0]
    npt.assert_array_equal(default, at_rest)
    lower = simulate_trials(coherence=0.15, n_trials=200, seed=1, s0=0.02, **REF)[0]
    assert np.median(lower) > np.median(default)  # further from threshold: slower


def test_start_above_threshold_is_a_non_decision():
    """A network already committed before the stimulus makes no stimulus-driven choice."""
    above = th.threshold_gating() + 0.01
    times, choices, rates = simulate_trials(coherence=0.15, n_trials=10, s0=above, ndt=200.0, seed=1,
                                            record_rates=True, **REF)
    npt.assert_array_equal(choices, -1)
    npt.assert_array_equal(times, c.MAX_TIME)
    assert np.isnan(rates["winner_at_decision"]).all()
    # high self-excitation and background current: the resting state itself is above threshold
    assert resting_state(0.30, 0.0, 1.05) > th.threshold_gating()
    _, choices = simulate_trials(0.30, 0.0, 1.05, 0.15, 10, seed=1)
    npt.assert_array_equal(choices, -1)


def test_time_step():
    settings = dict(coherence=0.15, n_trials=4000, **REF)
    t1, c1 = simulate_trials(dt=1.0, seed=12, **settings)
    t2, c2 = simulate_trials(dt=0.5, seed=13, **settings)
    npt.assert_array_equal(t2 * 2, np.round(t2 * 2))  # multiples of 0.5 ms
    assert not np.array_equal(t2, np.round(t2))
    assert np.median(t2[c2 == 1]) == pytest.approx(np.median(t1[c1 == 1]), rel=0.03)
    assert (c2 == 1).mean() == pytest.approx((c1 == 1).mean(), abs=0.02)


def test_max_time():
    times, choices = simulate_trials(coherence=0.15, n_trials=200, max_time=800.0, seed=14, **REF)
    assert (choices == -1).any()
    npt.assert_array_equal(times[choices == -1], 800.0)
    assert times.max() <= 800.0


def test_record_rates():
    t0, c0 = simulate_trials(coherence=0.05, n_trials=300, seed=8, **REF)
    t1, c1, rates = simulate_trials(coherence=0.05, n_trials=300, seed=8, record_rates=True, **REF)
    npt.assert_array_equal(t0, t1)
    npt.assert_array_equal(c0, c1)
    assert tuple(rates) == RATE_NAMES
    decided = c1 != -1
    assert decided.any() and (~decided).any()
    assert (rates["winner_at_decision"][decided] > rates["loser_at_decision"][decided]).all()
    assert np.isnan(rates["winner_at_decision"][~decided]).all()
    assert (rates["pop1_mean_first_100ms"] > 0).all()
    assert np.isfinite(rates["pop2_at_100ms"]).all()


@pytest.mark.parametrize("kwargs", [dict(n_trials=-1), dict(coherence=1.5), dict(threshold=0.0),
                                    dict(dt=0.0), dict(max_time=0.5), dict(sigma_noise=-1.0)])
def test_invalid_arguments(kwargs):
    arguments = dict(coherence=0.15, n_trials=10, **REF)
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        simulate_trials(**arguments)


def test_zero_trials():
    times, choices = simulate_trials(coherence=0.15, n_trials=0, **REF)
    assert times.shape == choices.shape == (0,)
