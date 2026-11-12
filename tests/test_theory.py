"""Tests of the deterministic analysis."""
import numpy as np
import pytest

from wwparrecdl import constants as c
from wwparrecdl import simulate_trials
from wwparrecdl import theory as th


def test_rate_function():
    assert th.rate(c.B / c.A) == pytest.approx(1 / c.D)  # removable singularity
    assert th.rate(c.B / c.A + 1e-9) == pytest.approx(1 / c.D, rel=1e-6)
    assert th.rate(0.0) < 1e-5  # far below threshold current
    x = 1.0  # far above: linear regime
    assert th.rate(x) == pytest.approx(c.A * x - c.B, rel=1e-6)
    values = th.rate(np.linspace(0.2, 0.6, 50))
    assert values.shape == (50,) and (np.diff(values) > 0).all()


def test_reference_point_matches_published_analysis():
    """lambda = 1.251 /s at the reference point, as derived for the ridge analysis."""
    nf = th.normal_form(*th.REFERENCE, c.I0)
    assert nf["lambda"] == pytest.approx(1.251, abs=1e-3)
    assert nf["S_star"] == pytest.approx(0.1708, abs=1e-4)
    assert nf["H_star"] == pytest.approx(3.214, abs=1e-3)
    assert nf["n_symmetric_fixed_points"] == 1


def test_fixed_points_are_roots():
    for jll, beta in [(0.25, 1.0084), (0.30, 0.9751)]:
        roots = th.symmetric_fixed_points(jll, beta, c.I0)
        assert roots == sorted(roots)
        for s in roots:
            assert abs(th.symmetric_drift(s, jll, beta, c.I0)) < 1e-9


def test_three_fixed_points_at_strong_self_excitation():
    assert len(th.symmetric_fixed_points(0.30, 0.9751, c.I0)) == 3


def test_iso_lambda_ridge_points():
    target = th.normal_form(*th.REFERENCE, c.I0)["lambda"]
    for jll, expected in [(0.25, 1.0084), (0.27, 0.9935), (0.30, 0.9751)]:
        beta = th.iso_lambda_beta(jll, c.I0, target)
        assert beta == pytest.approx(expected, abs=1e-4)
        assert th.normal_form(jll, beta, c.I0)["lambda"] == pytest.approx(target, abs=1e-6)


def test_iso_lambda_out_of_range():
    with pytest.raises(ValueError):
        th.iso_lambda_beta(0.27, c.I0, target_lambda=1e6)


def test_background_current_enters_only_through_beta_times_i0():
    a = th.normal_form(0.27, 1.0, 0.329)
    b = th.normal_form(0.27, 0.329 / c.I0, c.I0)
    assert a["lambda"] == pytest.approx(b["lambda"], abs=1e-9)


def test_winner_attractor_rate():
    assert th.winner_attractor_rate(0.25, 1.0084, 0.15, c.I0) == pytest.approx(24.09, abs=0.02)
    assert th.winner_attractor_rate(0.30, 0.9751, 0.15, c.I0) == pytest.approx(36.83, abs=0.02)


def test_threshold_gating_matches_simulator():
    """Noiseless trials cross the threshold when S reaches threshold_gating()."""
    assert th.threshold_gating(15.0) == pytest.approx(0.4902, abs=1e-4)
    assert th.threshold_gating(10.0) == pytest.approx(0.3906, abs=1e-4)
    _, _, rates = simulate_trials(c.REFERENCE_JLL, c.REFERENCE_JLR, 1.0, 0.5, 1, sigma_noise=0.0,
                                  seed=1, record_rates=True)
    # The threshold is on S, so at the crossing the winner's instantaneous rate H(x) is above
    # 15 Hz but still below its attractor rate.
    attractor_rate = th.winner_attractor_rate(c.REFERENCE_JLL, 1.0, 0.5, c.I0)
    assert 15.0 < rates["winner_at_decision"][0] < attractor_rate


def test_noise_sd():
    assert th.noise_sd() == pytest.approx(0.02 / np.sqrt(2))
    assert th.noise_sd(sigma_noise=0.03) == pytest.approx(0.03 / np.sqrt(2))


def test_resting_state_is_below_stimulated_fixed_point():
    rest = th.symmetric_fixed_points(*th.REFERENCE, c.I0, stimulus_current=0.0)[0]
    assert rest < th.normal_form(*th.REFERENCE, c.I0)["S_star"]
