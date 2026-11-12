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


def test_mean_rate():
    x = np.linspace(0.3, 0.5, 9)
    np.testing.assert_array_equal(th.mean_rate(x, 0.0), th.rate(x))
    assert (th.mean_rate(x, th.noise_sd()) > th.rate(x)).all()  # H is convex
    # Far above threshold H is linear, so averaging changes nothing
    assert th.mean_rate(1.0, 0.02) == pytest.approx(th.rate(1.0), rel=1e-9)
    samples = np.random.default_rng(0).normal(0.37, 0.02, 400000)
    assert th.mean_rate(0.37, 0.02) == pytest.approx(th.rate(samples).mean(), rel=2e-3)


def test_noise_raises_the_growth_rate():
    deterministic = th.normal_form(*th.REFERENCE, c.I0)
    averaged = th.normal_form(*th.REFERENCE, c.I0, noise_sd=th.noise_sd())
    assert averaged["lambda"] == pytest.approx(2.203, abs=2e-3)
    assert averaged["lambda"] > deterministic["lambda"]
    assert averaged["S_star"] > deterministic["S_star"]


def test_noise_averaged_iso_lambda_is_steeper():
    sd = th.noise_sd()
    plain = th.normal_form(*th.REFERENCE, c.I0)["lambda"]
    averaged = th.normal_form(*th.REFERENCE, c.I0, noise_sd=sd)["lambda"]
    low = th.iso_lambda_beta(0.25, c.I0, averaged, noise_sd=sd) - th.iso_lambda_beta(0.25, c.I0, plain)
    high = th.iso_lambda_beta(0.30, c.I0, averaged, noise_sd=sd) - th.iso_lambda_beta(0.30, c.I0, plain)
    assert low > 0.001 and high < -0.002


def test_reduced_model_parameters():
    model = th.reduced_model(*th.REFERENCE)
    assert model["threshold_u"] == pytest.approx(2 * (th.threshold_gating() - model["S_star"]))
    assert model["gain"] == pytest.approx(model["g"] / model["threshold_u"])
    lower = th.reduced_model(*th.REFERENCE, threshold=10.0)
    assert lower["lambda"] == model["lambda"] and lower["gain"] > model["gain"]
    with pytest.raises(ValueError):
        th.reduced_model(*th.REFERENCE, threshold=2.0)  # threshold below the symmetric state


def test_first_passage_symmetries_and_limits():
    p, t, t_up = th.first_passage(2.0, 0.0, 0.06, 0.6)
    assert p == pytest.approx(0.5, abs=1e-9) and t == pytest.approx(t_up, rel=1e-9)
    p_pos, t_pos, _ = th.first_passage(2.0, 0.05, 0.06, 0.6)
    p_neg, t_neg, _ = th.first_passage(2.0, -0.05, 0.06, 0.6)
    assert p_pos == pytest.approx(1 - p_neg, abs=1e-9) and t_pos == pytest.approx(t_neg, rel=1e-9)
    # Strong drift: the time approaches the noiseless one, ln(1 + growth*threshold/drift) / growth
    p, t, t_up = th.first_passage(2.0, 2.0, 0.01, 0.6)
    assert p == pytest.approx(1.0, abs=1e-6)
    assert t == pytest.approx(np.log(1 + 2.0 * 0.6 / 2.0) / 2.0, rel=5e-3)


def test_first_passage_matches_direct_simulation():
    growth, drift, noise, threshold_u = 2.2, 0.047, 0.06, 0.58
    p, t, t_up = th.first_passage(growth, drift, noise, threshold_u)
    rng = np.random.default_rng(1)
    dt, u = 5e-4, np.zeros(20000)
    exit_time, upper = np.full(u.size, np.nan), np.zeros(u.size, bool)
    for step in range(1, 40001):
        active = np.isnan(exit_time)
        if not active.any():
            break
        u[active] += (growth * u[active] + drift) * dt + noise * np.sqrt(dt) * rng.standard_normal(active.sum())
        crossed = active & (np.abs(u) >= threshold_u)
        exit_time[crossed], upper[crossed] = step * dt, u[crossed] > 0
    assert upper.mean() == pytest.approx(p, abs=0.012)
    assert np.nanmean(exit_time) == pytest.approx(t, rel=0.02)
    assert exit_time[upper].mean() == pytest.approx(t_up, rel=0.02)


def test_decision_statistics_follow_coherence():
    stats = [th.decision_statistics(*th.REFERENCE, coherence) for coherence in (0.0, 0.064, 0.256)]
    assert stats[0]["accuracy"] == pytest.approx(0.5, abs=1e-9)
    assert stats[0]["accuracy"] < stats[1]["accuracy"] < stats[2]["accuracy"]
    assert stats[0]["mean_time"] > stats[1]["mean_time"] > stats[2]["mean_time"]
    mirrored = th.decision_statistics(*th.REFERENCE, -0.064)
    assert mirrored["accuracy"] == pytest.approx(1 - stats[1]["accuracy"], abs=1e-9)


def test_reduced_model_approximates_the_simulator():
    """The reduced model is an approximation: accuracy within 0.06 and mean time within 12%."""
    for coherence in (0.064, 0.256):
        times, choices = simulate_trials(c.REFERENCE_JLL, c.REFERENCE_JLR, 1.0, coherence, 6000, seed=3)
        predicted = th.decision_statistics(*th.REFERENCE, coherence)
        decided = choices != -1
        assert predicted["accuracy"] == pytest.approx((choices == 1).sum() / decided.sum(), abs=0.06)
        assert predicted["mean_time_correct"] == pytest.approx(times[choices == 1].mean(), rel=0.12)
