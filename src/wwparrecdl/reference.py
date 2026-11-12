"""Readable pure-Python implementation of one trial of the model.

It performs the same operations in the same order as the Cython simulator and draws
from the same random stream, so for a given generator the two return identical times and
choices. It can also return the full trajectory. It is several hundred times slower: use
it to inspect single trials and to check the fast simulator, not to generate datasets.
"""
import math

import numpy as np

from . import constants as c
from ._simulator import resting_state


def _rate(x):
    y = c.A * x - c.B
    return y / (1.0 - math.exp(-c.D * y)) if y != 0.0 else 1.0 / c.D


def _normal_pair(rng):
    """Two independent standard normals by the polar Box-Muller method."""
    while True:
        u = 2.0 * rng.random() - 1.0
        v = 2.0 * rng.random() - 1.0
        w = u * u + v * v
        if 0.0 < w < 1.0:
            break
    w = math.sqrt(-2.0 * math.log(w) / w)
    return u * w, v * w


def simulate_trial(jll=c.REFERENCE_JLL, jlr=c.REFERENCE_JLR, beta=c.REFERENCE_BETA, coherence=0.15, *,
                   ndt=0.0, threshold=c.THRESHOLD, i0=c.I0, sigma_noise=None, s0=None, dt=c.DT,
                   max_time=c.MAX_TIME, rng=None, return_trajectory=False):
    """Simulate one trial.

    Parameters
    ----------
    jll, jlr, beta, coherence, ndt, threshold, i0, sigma_noise, s0, dt, max_time
        As in :func:`wwparrecdl.simulate_trials`.
    rng : numpy.random.Generator or seed, optional
        Random generator, or anything accepted by ``numpy.random.default_rng``.
    return_trajectory : bool
        Also return the time course of the trial.

    Returns
    -------
    time : float
        Time of the threshold crossing plus ``ndt`` (ms); ``max_time`` if undecided.
    choice : int
        1 if population 1 won, 0 if population 2 won, -1 for a non-decision (no crossing
        within ``max_time``, or a starting state already at or above the threshold).
    trajectory : dict of ndarray, only if ``return_trajectory``
        ``t`` (ms after stimulus onset), ``s1``, ``s2`` (gating variables), ``r1``, ``r2``
        (firing rates ``H(x)`` in Hz) and ``noise1``, ``noise2`` (noise currents in nA).
        The first entry is the starting state, with the rates it produces; each later
        entry is the state after one step. Rates in the last entry are NaN.
    """
    rng = np.random.default_rng(rng)
    sigma = i0 / c.NOISE_RATIO if sigma_noise is None else sigma_noise
    drive = beta * i0
    stimulus = c.J_EXT * c.MU0
    stim_1 = stimulus * (1.0 + coherence)
    stim_2 = stimulus * (1.0 - coherence)
    rate_to_gating = threshold * c.GAMMA * c.TAU_S
    s_threshold = rate_to_gating / (1.0 + rate_to_gating)
    noise_sd = sigma / math.sqrt(2.0)
    noise_decay = math.exp(-dt / c.TAU_NOISE)
    noise_kick = noise_sd * math.sqrt(1.0 - noise_decay * noise_decay)
    max_steps = math.ceil(max_time / dt - 1e-9)

    s1 = s2 = resting_state(jll, jlr, beta, i0) if s0 is None else s0
    z1, z2 = _normal_pair(rng)
    n1, n2 = noise_sd * z1, noise_sd * z2
    time, choice = max_time, -1
    rows = [(0.0, s1, s2, math.nan, math.nan, n1, n2)]

    for t in range(max_steps if s1 < s_threshold else 0):
        r1 = _rate(jll * s1 - jlr * s2 + stim_1 + drive + n1)
        r2 = _rate(jll * s2 - jlr * s1 + stim_2 + drive + n2)
        if return_trajectory:
            rows[-1] = rows[-1][:3] + (r1, r2) + rows[-1][5:]

        s1 = s1 + (-s1 / c.TAU_S + (1.0 - s1) * c.GAMMA * r1) * dt
        s2 = s2 + (-s2 / c.TAU_S + (1.0 - s2) * c.GAMMA * r2) * dt

        z1, z2 = _normal_pair(rng)
        n1 = n1 * noise_decay + noise_kick * z1
        n2 = n2 * noise_decay + noise_kick * z2

        if return_trajectory:
            rows.append(((t + 1) * dt, s1, s2, math.nan, math.nan, n1, n2))
        if s1 >= s_threshold or s2 >= s_threshold:
            time, choice = (t + 1) * dt + ndt, int(s1 > s2)
            break

    if return_trajectory:
        columns = np.array(rows).T
        return time, choice, dict(zip(("t", "s1", "s2", "r1", "r2", "noise1", "noise2"), columns))
    return time, choice
