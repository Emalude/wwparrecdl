"""Deterministic analysis of the extended reduced Wong & Wang model.

Fixed points of the noiseless model and the normal-form quantities used to predict the
``jll``-``beta`` identifiability ridge (after Roxin & Ledberg, 2008).

Units here are seconds, nA and Hz, so rates of change are per second. Functions take the
background current ``i0`` explicitly because the ridge depends on it.
"""
import numpy as np

from . import constants as c

GAMMA = c.GAMMA_PER_S  #: 1/s
TAU_S = c.TAU_S / 1000  #: s
STIMULUS_CURRENT = c.J_EXT * c.MU0  #: nA, input to each population at zero coherence

#: ``(jll, beta)`` of the reference point through which the ridge is drawn.
REFERENCE = (c.REFERENCE_JLL, c.REFERENCE_BETA)


def rate(x):
    """Input-output function ``H(x) = y / (1 - exp(-D*y))`` with ``y = A*x - B`` (Hz).

    ``x`` is the input current in nA. The removable singularity at ``y = 0`` is filled
    with its limit ``1/D``.
    """
    y = c.A * np.asarray(x, dtype=float) - c.B
    safe = np.where(y == 0, 1.0, y)
    return np.where(y == 0, 1.0 / c.D, safe / (1.0 - np.exp(-c.D * safe)))[()]


def symmetric_drift(s, jll, beta, i0, jlr=c.REFERENCE_JLR, stimulus_current=STIMULUS_CURRENT):
    """dS/dt (per second) on the symmetric manifold ``S1 = S2 = s`` at zero coherence.

    ``stimulus_current`` is the stimulus input to each population (nA); pass 0 for the
    network before stimulus onset.
    """
    x = (jll - jlr) * s + beta * i0 + stimulus_current
    return -s / TAU_S + (1.0 - s) * GAMMA * rate(x)


def symmetric_fixed_points(jll, beta, i0, jlr=c.REFERENCE_JLR, stimulus_current=STIMULUS_CURRENT):
    """All symmetric fixed points ``S*`` at zero coherence, in ascending order.

    Roots of :func:`symmetric_drift` are bracketed on a grid of 200,001 points in
    (0, 1) and refined by bisection.
    """
    grid = np.linspace(1e-4, 0.999, 200001)
    values = symmetric_drift(grid, jll, beta, i0, jlr, stimulus_current)
    roots = []
    for i in np.where(np.sign(values[:-1]) != np.sign(values[1:]))[0]:
        lo, hi = grid[i], grid[i + 1]
        sign_lo = np.sign(symmetric_drift(lo, jll, beta, i0, jlr, stimulus_current))
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.sign(symmetric_drift(mid, jll, beta, i0, jlr, stimulus_current)) == sign_lo:
                lo = mid
            else:
                hi = mid
        roots.append(0.5 * (lo + hi))
    return roots


def normal_form(jll, beta, i0, jlr=c.REFERENCE_JLR):
    """Linear normal-form quantities at the lowest symmetric fixed point.

    Returns
    -------
    dict
        ``S_star``, ``x_star`` (nA) and ``H_star`` (Hz): the fixed point, its input
        current and its firing rate. ``g``: effective gain ``(1 - S*) * gamma * H'(x*)``.
        ``lambda``: growth rate (1/s) of the antisymmetric mode ``S1 - S2``,
        ``g*(jll + jlr) - 1/tau_S - gamma*H(x*)``; positive when the symmetric state is
        unstable to a decision. ``n_symmetric_fixed_points``: number of symmetric fixed
        points (1 or 3).
    """
    roots = symmetric_fixed_points(jll, beta, i0, jlr)
    if not roots:
        raise ValueError(f"no symmetric fixed point for jll={jll}, beta={beta}, i0={i0}, jlr={jlr}")
    s = roots[0]
    x = (jll - jlr) * s + beta * i0 + STIMULUS_CURRENT
    eps = 1e-6
    g = (1 - s) * GAMMA * (rate(x + eps) - rate(x - eps)) / (2 * eps)
    return {
        "S_star": s, "x_star": x, "H_star": rate(x), "g": g,
        "lambda": g * (jll + jlr) - 1 / TAU_S - GAMMA * rate(x),
        "n_symmetric_fixed_points": len(roots),
    }


def iso_lambda_beta(jll, i0, target_lambda, lo=0.90, hi=1.10, jlr=c.REFERENCE_JLR):
    """Smallest ``beta`` in ``[lo, hi]`` at which ``lambda`` equals ``target_lambda``.

    ``lambda`` is not monotone in ``beta`` over the whole range (the lowest symmetric
    fixed point can vanish in a saddle-node bifurcation), so the first upward crossing is
    bracketed on a grid of step 0.0005 before bisecting.
    """
    grid = np.arange(lo, hi, 0.0005)
    values = np.array([normal_form(jll, b, i0, jlr)["lambda"] for b in grid]) - target_lambda
    crossings = np.where((values[:-1] < 0) & (values[1:] >= 0))[0]
    if not len(crossings):
        raise ValueError(f"no iso-lambda beta in [{lo}, {hi}] for jll={jll}")
    lo, hi = grid[crossings[0]], grid[crossings[0] + 1]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if normal_form(jll, mid, i0, jlr)["lambda"] < target_lambda:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def winner_attractor_rate(jll, beta, coherence, i0, jlr=c.REFERENCE_JLR):
    """Firing rate (Hz) of the winning population at the decision attractor.

    The noiseless model, without a threshold, is integrated for 40 s from a state biased
    towards population 1. Simulated trials stop at the threshold, before reaching it.
    """
    s_win, s_lose = 0.5, 0.05
    for _ in range(40000):
        x_win = jll * s_win - jlr * s_lose + STIMULUS_CURRENT * (1 + coherence) + beta * i0
        x_lose = jll * s_lose - jlr * s_win + STIMULUS_CURRENT * (1 - coherence) + beta * i0
        s_win += 1e-3 * (-s_win / TAU_S + (1 - s_win) * GAMMA * rate(x_win))
        s_lose += 1e-3 * (-s_lose / TAU_S + (1 - s_lose) * GAMMA * rate(x_lose))
    return rate(x_win)


def noise_sd(i0=c.I0, sigma_noise=None):
    """Stationary standard deviation (nA) of each noise current: ``sigma_noise / sqrt(2)``."""
    return (i0 / c.NOISE_RATIO if sigma_noise is None else sigma_noise) / np.sqrt(2.0)


def threshold_gating(threshold=c.THRESHOLD):
    """Value of the gating variable S at which the simulator's threshold (Hz) is crossed."""
    k = threshold * GAMMA * TAU_S
    return k / (1 + k)
