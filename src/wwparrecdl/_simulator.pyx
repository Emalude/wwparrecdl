# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Fast simulator of the extended reduced Wong & Wang (2006) decision model.

The model and the numerical scheme are described in ``docs/model.md``. Units: time in
ms, currents in nA, rates in Hz.

Numerical scheme
----------------
* Gating variables are integrated with the Euler method, in double precision.
* Noise currents are Ornstein-Uhlenbeck processes advanced with their exact update, so
  their statistics do not depend on the step size.
* Each trial starts from the resting state of the network before stimulus onset, with
  the noise currents drawn from their stationary distribution.
* Random numbers come from a NumPy bit generator (PCG64 by default). There is no global
  state: calls with different generators can run in parallel threads, and the main loop
  releases the GIL.
"""
import numpy as np
cimport numpy as np

from cpython.pycapsule cimport PyCapsule_GetPointer
from libc.math cimport ceil, exp, log, sqrt
from numpy.random cimport bitgen_t

from wwparrecdl import constants as _c

np.import_array()

cdef double A = _c.A, B = _c.B, D = _c.D
cdef double GAMMA = _c.GAMMA, TAU_S = _c.TAU_S, TAU_NOISE = _c.TAU_NOISE
cdef double STIMULUS = _c.J_EXT * _c.MU0
cdef double RATE_WINDOW = _c.RATE_WINDOW

#: Keys of the firing-rate dictionary returned by ``simulate_trials(record_rates=True)``.
RATE_NAMES = ("winner_at_decision", "loser_at_decision", "pop1_at_100ms", "pop2_at_100ms",
              "pop1_mean_first_100ms", "pop2_mean_first_100ms")


cdef struct Settings:
    # Quantities shared by all trials of one call
    double jll, jlr, drive, stim_1, stim_2
    double dt, s0, s_threshold
    double noise_sd, noise_decay, noise_kick
    int max_steps, rate_steps


cdef inline double _rate(double x) noexcept nogil:
    """Input-output function H(x) in Hz; the singularity at A*x = B is filled with its limit."""
    cdef double y = A * x - B
    if y == 0.0:
        return 1.0 / D
    return y / (1.0 - exp(-D * y))


cdef inline void _normal_pair(bitgen_t* rng, double* z1, double* z2) noexcept nogil:
    """Two independent standard normals by the polar Box-Muller method."""
    cdef double u, v, w
    while True:
        u = 2.0 * rng.next_double(rng.state) - 1.0
        v = 2.0 * rng.next_double(rng.state) - 1.0
        w = u * u + v * v
        if 0.0 < w < 1.0:
            break
    w = sqrt(-2.0 * log(w) / w)
    z1[0] = u * w
    z2[0] = v * w


cdef double _resting_state(double jll, double jlr, double drive) noexcept nogil:
    """Lowest symmetric fixed point S1 = S2 = S of the noiseless network without stimulus.

    Root of f(S) = -S/tau_S + (1 - S)*gamma*H((jll - jlr)*S + drive). f(0) > 0 and
    f(1) < 0, so a root exists; the first sign change on a grid of 2000 intervals is
    refined by bisection.
    """
    cdef int i, n = 2000
    cdef double lo = 0.0, hi = 1.0, mid, s
    for i in range(1, n + 1):
        s = <double>i / n
        if -s / TAU_S + (1.0 - s) * GAMMA * _rate((jll - jlr) * s + drive) <= 0.0:
            hi = s
            break
        lo = s
    for i in range(60):
        mid = 0.5 * (lo + hi)
        if -mid / TAU_S + (1.0 - mid) * GAMMA * _rate((jll - jlr) * mid + drive) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


cdef int _trial(bitgen_t* rng, const Settings* p, int* decision_step, double* rates) noexcept nogil:
    """Integrate one trial.

    Returns 1 if population 1 reaches the threshold first, 0 if population 2 does, and -1
    if neither does within ``p.max_steps``. ``decision_step`` receives the zero-based index
    of the crossing step. If ``rates`` is not NULL it receives six firing rates, ordered
    as in ``RATE_NAMES``.
    """
    cdef int t, pop1_wins
    cdef double s1 = p.s0, s2 = p.s0
    cdef double n1, n2, z1, z2, r1, r2
    cdef double sum_1 = 0.0, sum_2 = 0.0

    _normal_pair(rng, &z1, &z2)
    n1 = p.noise_sd * z1
    n2 = p.noise_sd * z2

    for t in range(p.max_steps):
        r1 = _rate(p.jll * s1 - p.jlr * s2 + p.stim_1 + p.drive + n1)
        r2 = _rate(p.jll * s2 - p.jlr * s1 + p.stim_2 + p.drive + n2)

        s1 = s1 + (-s1 / TAU_S + (1.0 - s1) * GAMMA * r1) * p.dt
        s2 = s2 + (-s2 / TAU_S + (1.0 - s2) * GAMMA * r2) * p.dt

        _normal_pair(rng, &z1, &z2)
        n1 = n1 * p.noise_decay + p.noise_kick * z1
        n2 = n2 * p.noise_decay + p.noise_kick * z2

        if rates != NULL and t < p.rate_steps:
            sum_1 += r1
            sum_2 += r2
            rates[4] = sum_1 / (t + 1)
            rates[5] = sum_2 / (t + 1)
            if t == p.rate_steps - 1:
                rates[2] = r1
                rates[3] = r2

        if s1 >= p.s_threshold or s2 >= p.s_threshold:
            decision_step[0] = t
            pop1_wins = s1 > s2
            if rates != NULL:
                rates[0] = r1 if pop1_wins else r2
                rates[1] = r2 if pop1_wins else r1
            return pop1_wins

    decision_step[0] = p.max_steps
    return -1


def resting_state(double jll, double jlr, double beta, i0=None):
    """Gating variable of both populations at rest, before stimulus onset.

    This is the lowest symmetric fixed point of the noiseless network without stimulus
    input, and the default starting state of every trial. For strong self-excitation and
    background current the low state does not exist and the result is the high symmetric
    state, which can lie above the decision threshold. Such a network has committed before
    the stimulus arrives, and :func:`simulate_trials` reports all its trials as non-decisions.
    """
    cdef double background = _c.I0 if i0 is None else i0
    return _resting_state(jll, jlr, beta * background)


def simulate_trials(double jll, double jlr, double beta, double coherence, Py_ssize_t n_trials, *,
                    double ndt=0.0, double threshold=_c.THRESHOLD, i0=None, sigma_noise=None, s0=None,
                    double dt=_c.DT, double max_time=_c.MAX_TIME, seed=None, bint record_rates=False):
    """Simulate trials of one parameter set.

    Parameters
    ----------
    jll : float
        Self-excitation strength (nA).
    jlr : float
        Cross-inhibition strength (nA).
    beta : float
        Multiplier of the background current ``i0``.
    coherence : float
        Motion coherence as a fraction in [-1, 1]. Population 1 receives
        ``J_ext*mu0*(1 + coherence)`` and population 2 ``J_ext*mu0*(1 - coherence)``.
    n_trials : int
        Number of trials.
    ndt : float, optional
        Non-decision time (ms) added to the decision time of decided trials.
    threshold : float, optional
        Decision threshold (Hz). Default 15.
    i0 : float, optional
        Background current (nA). Default ``constants.I0``.
    sigma_noise : float, optional
        Noise amplitude (nA) as defined by Wong & Wang (2006); each noise current has
        stationary standard deviation ``sigma_noise / sqrt(2)``. Default
        ``i0 / constants.NOISE_RATIO``.
    s0 : float, optional
        Starting value of both gating variables. Default: :func:`resting_state`.
    dt : float, optional
        Integration step (ms). Default 1.
    max_time : float, optional
        Longest decision time simulated (ms). Default 2500.
    seed : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Anything accepted by ``numpy.random.default_rng``. A given seed yields the same
        random stream on every platform. Passing a ``Generator`` continues its stream.
    record_rates : bool, optional
        Also return firing rates (see below).

    Returns
    -------
    times : ndarray of float64, shape (n_trials,)
        Time of the threshold crossing after stimulus onset plus ``ndt`` (ms);
        ``max_time`` for undecided trials.
    choices : ndarray of int64, shape (n_trials,)
        1 if population 1 won (the correct choice when ``coherence > 0``), 0 if
        population 2 won, -1 for a non-decision: neither population reached the threshold
        within ``max_time``, or the starting state was already at or above it, so that no
        choice was driven by the stimulus.
    rates : dict of ndarray, only if ``record_rates``
        Per-trial firing rates ``H(x)`` in Hz, NaN where undefined. Keys (``RATE_NAMES``):
        ``winner_at_decision`` and ``loser_at_decision``, on the step of the crossing;
        ``pop1_at_100ms`` and ``pop2_at_100ms``, 100 ms after stimulus onset; and
        ``pop1_mean_first_100ms`` and ``pop2_mean_first_100ms``, the mean over the first
        100 ms (or up to the decision, if it came first).
    """
    if n_trials < 0:
        raise ValueError(f"n_trials must be non-negative, got {n_trials}")
    if not -1.0 <= coherence <= 1.0:
        raise ValueError(f"coherence is a fraction in [-1, 1], got {coherence}")
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    if dt <= 0 or max_time < dt:
        raise ValueError(f"need 0 < dt <= max_time, got dt={dt}, max_time={max_time}")

    cdef double background = _c.I0 if i0 is None else i0
    cdef double sigma = background / _c.NOISE_RATIO if sigma_noise is None else sigma_noise
    if sigma < 0:
        raise ValueError(f"sigma_noise must be non-negative, got {sigma}")
    cdef double rate_to_gating = threshold * GAMMA * TAU_S

    cdef Settings p
    p.jll, p.jlr, p.drive = jll, jlr, beta * background
    p.stim_1 = STIMULUS * (1.0 + coherence)
    p.stim_2 = STIMULUS * (1.0 - coherence)
    p.dt = dt
    p.s0 = _resting_state(jll, jlr, p.drive) if s0 is None else s0
    p.s_threshold = rate_to_gating / (1.0 + rate_to_gating)
    p.noise_sd = sigma / sqrt(2.0)
    p.noise_decay = exp(-dt / TAU_NOISE)
    p.noise_kick = p.noise_sd * sqrt(1.0 - p.noise_decay * p.noise_decay)
    p.max_steps = <int>ceil(max_time / dt - 1e-9)
    p.rate_steps = <int>ceil(RATE_WINDOW / dt - 1e-9)

    cdef np.ndarray[np.float64_t, ndim=1] times = np.empty(n_trials, dtype=np.float64)
    cdef np.ndarray[np.int64_t, ndim=1] choices = np.empty(n_trials, dtype=np.int64)
    cdef np.ndarray[np.float64_t, ndim=2] rates = np.full((n_trials if record_rates else 0, 6), np.nan,
                                                          dtype=np.float64)
    cdef Py_ssize_t j
    cdef int step, choice

    bit_generator = np.random.default_rng(seed).bit_generator
    cdef bitgen_t* rng = <bitgen_t*>PyCapsule_GetPointer(bit_generator.capsule, "BitGenerator")

    if p.s0 >= p.s_threshold:
        choices[:] = -1
        times[:] = max_time
    else:
        with bit_generator.lock, nogil:
            for j in range(n_trials):
                choice = _trial(rng, &p, &step, &rates[j, 0] if record_rates else NULL)
                choices[j] = choice
                times[j] = (step + 1) * dt + ndt if choice != -1 else max_time

    if record_rates:
        return times, choices, {name: rates[:, k] for k, name in enumerate(RATE_NAMES)}
    return times, choices
