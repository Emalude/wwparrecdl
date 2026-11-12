"""Analysis of the extended reduced Wong & Wang model.

Fixed points, the linear normal form around the symmetric state (after Roxin & Ledberg,
2008) and a one-dimensional reduced model of the decision, used to predict the
``jll``-``beta`` identifiability ridge.

Functions that take ``noise_sd`` replace the input-output function ``H`` by its average
over the noise current, ``E[H(x + n)]`` with ``n ~ N(0, noise_sd**2)``. This is the
effective transfer function seen by the gating variables, which are a hundred times
slower than the noise. ``noise_sd=0`` gives the noiseless model.

Units here are seconds, nA and Hz, so rates of change are per second. Functions take the
background current ``i0`` explicitly because the ridge depends on it.
"""
import numpy as np

from . import constants as c

GAMMA = c.GAMMA_PER_S  #: 1/s
TAU_S = c.TAU_S / 1000  #: s
TAU_NOISE = c.TAU_NOISE / 1000  #: s
STIMULUS_CURRENT = c.J_EXT * c.MU0  #: nA, input to each population at zero coherence

#: ``(jll, beta)`` of the reference point through which the ridge is drawn.
REFERENCE = (c.REFERENCE_JLL, c.REFERENCE_BETA)

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(61)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def rate(x):
    """Input-output function ``H(x) = y / (1 - exp(-D*y))`` with ``y = A*x - B`` (Hz).

    ``x`` is the input current in nA. The removable singularity at ``y = 0`` is filled
    with its limit ``1/D``.
    """
    y = c.A * np.asarray(x, dtype=float) - c.B
    safe = np.where(y == 0, 1.0, y)
    return np.where(y == 0, 1.0 / c.D, safe / (1.0 - np.exp(-c.D * safe)))[()]


def mean_rate(x, noise_sd=0.0):
    """Average of ``H(x + n)`` over Gaussian noise ``n`` of standard deviation ``noise_sd``.

    Computed by Gauss-Hermite quadrature with 61 nodes. ``H`` is convex, so the average is
    never below ``H(x)``.
    """
    if noise_sd == 0:
        return rate(x)
    x = np.asarray(x, dtype=float)
    return (rate(x[..., None] + noise_sd * _NODES) @ _WEIGHTS)[()]


def noise_sd(i0=c.I0, sigma_noise=None):
    """Stationary standard deviation (nA) of each noise current: ``sigma_noise / sqrt(2)``."""
    return (i0 / c.NOISE_RATIO if sigma_noise is None else sigma_noise) / np.sqrt(2.0)


def threshold_gating(threshold=c.THRESHOLD):
    """Value of the gating variable S at which the simulator's threshold (Hz) is crossed."""
    k = threshold * GAMMA * TAU_S
    return k / (1 + k)


def symmetric_drift(s, jll, beta, i0, jlr=c.REFERENCE_JLR, stimulus_current=STIMULUS_CURRENT, noise_sd=0.0):
    """dS/dt (per second) on the symmetric manifold ``S1 = S2 = s`` at zero coherence.

    ``stimulus_current`` is the stimulus input to each population (nA); pass 0 for the
    network before stimulus onset.
    """
    x = (jll - jlr) * s + beta * i0 + stimulus_current
    return -s / TAU_S + (1.0 - s) * GAMMA * mean_rate(x, noise_sd)


def symmetric_fixed_points(jll, beta, i0, jlr=c.REFERENCE_JLR, stimulus_current=STIMULUS_CURRENT, noise_sd=0.0):
    """All symmetric fixed points ``S*`` at zero coherence, in ascending order.

    Roots of :func:`symmetric_drift` are bracketed on a grid of 4,001 points in (0, 1) and
    refined by bisection.
    """
    def drift(s):
        return symmetric_drift(s, jll, beta, i0, jlr, stimulus_current, noise_sd)

    grid = np.linspace(1e-4, 0.999, 4001)
    values = drift(grid)
    roots = []
    for i in np.where(np.sign(values[:-1]) != np.sign(values[1:]))[0]:
        lo, hi = grid[i], grid[i + 1]
        sign_lo = np.sign(values[i])
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.sign(drift(mid)) == sign_lo:
                lo = mid
            else:
                hi = mid
        roots.append(0.5 * (lo + hi))
    return roots


def normal_form(jll, beta, i0, jlr=c.REFERENCE_JLR, noise_sd=0.0):
    """Linear normal-form quantities at the lowest symmetric fixed point.

    Returns
    -------
    dict
        ``S_star``, ``x_star`` (nA) and ``H_star`` (Hz): the fixed point, its input
        current and its (mean) firing rate. ``g``: effective gain
        ``(1 - S*) * gamma * H'(x*)``. ``lambda``: growth rate (1/s) of the antisymmetric
        mode ``S1 - S2``, ``g*(jll + jlr) - 1/tau_S - gamma*H(x*)``; positive when the
        symmetric state is unstable to a decision. ``n_symmetric_fixed_points``: number of
        symmetric fixed points (1 or 3). With ``noise_sd > 0``, ``H`` is the
        noise-averaged transfer function.
    """
    roots = symmetric_fixed_points(jll, beta, i0, jlr, noise_sd=noise_sd)
    if not roots:
        raise ValueError(f"no symmetric fixed point for jll={jll}, beta={beta}, i0={i0}, jlr={jlr}")
    s = roots[0]
    x = (jll - jlr) * s + beta * i0 + STIMULUS_CURRENT
    eps = 1e-6
    g = (1 - s) * GAMMA * (mean_rate(x + eps, noise_sd) - mean_rate(x - eps, noise_sd)) / (2 * eps)
    h = mean_rate(x, noise_sd)
    return {
        "S_star": s, "x_star": x, "H_star": h, "g": g,
        "lambda": g * (jll + jlr) - 1 / TAU_S - GAMMA * h,
        "n_symmetric_fixed_points": len(roots),
    }


def iso_lambda_beta(jll, i0, target_lambda, lo=0.90, hi=1.10, jlr=c.REFERENCE_JLR, noise_sd=0.0):
    """Smallest ``beta`` in ``[lo, hi]`` at which ``lambda`` equals ``target_lambda``.

    ``lambda`` is not monotone in ``beta`` over the whole range (the lowest symmetric
    fixed point can vanish in a saddle-node bifurcation), so the first upward crossing is
    bracketed on a grid of step 0.0005 before bisecting.
    """
    def gap(beta):
        return normal_form(jll, beta, i0, jlr, noise_sd)["lambda"] - target_lambda

    grid = np.arange(lo, hi, 0.0005)
    values = np.array([gap(b) for b in grid])
    crossings = np.where((values[:-1] < 0) & (values[1:] >= 0))[0]
    if not len(crossings):
        raise ValueError(f"no iso-lambda beta in [{lo}, {hi}] for jll={jll}")
    lo, hi = grid[crossings[0]], grid[crossings[0] + 1]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if gap(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def reduced_model(jll, beta, i0=c.I0, jlr=c.REFERENCE_JLR, threshold=c.THRESHOLD, sigma_noise=None):
    """Parameters of the one-dimensional reduced model of the decision.

    Linearising the noise-averaged model around its symmetric state, the difference
    ``u = S1 - S2`` follows

        du/dt = lambda*u + g*(2*J_ext*mu0*c + n1 - n2)

    for coherence ``c``, and a decision is made when ``|u|`` reaches
    ``threshold_u = 2*(S_threshold - S*)``, with the sum ``S1 + S2`` held at its
    symmetric value. The fast noise ``n1 - n2`` is replaced by white noise of the same
    integrated autocovariance, ``4*noise_sd**2*tau_noise``.

    Dividing ``u`` by ``threshold_u`` leaves two numbers: ``lambda`` and ``gain``, the
    factor ``g / threshold_u`` that scales stimulus and noise alike. Behaviour in the
    reduced model depends on ``jll`` and ``beta`` only through these two.

    Returns
    -------
    dict
        ``lambda`` (1/s), ``gain`` (1/(nA s)), and the unscaled ``g``, ``S_star``,
        ``threshold_u``, ``drift_per_coherence`` (1/s) and ``noise_u`` (per sqrt(s)).
    """
    sd = noise_sd(i0, sigma_noise)
    nf = normal_form(jll, beta, i0, jlr, sd)
    threshold_u = 2.0 * (threshold_gating(threshold) - nf["S_star"])
    if threshold_u <= 0:
        raise ValueError(f"the symmetric state S* = {nf['S_star']:.3f} is not below the threshold")
    return {
        "lambda": nf["lambda"], "gain": nf["g"] / threshold_u, "g": nf["g"], "S_star": nf["S_star"],
        "threshold_u": threshold_u, "drift_per_coherence": nf["g"] * 2.0 * STIMULUS_CURRENT,
        "noise_u": nf["g"] * 2.0 * sd * np.sqrt(TAU_NOISE),
    }


def _solve_tridiagonal(lower, diagonal, upper, rhs):
    """Thomas algorithm for a tridiagonal system (arrays are not modified)."""
    n = len(rhs)
    upper_mod, rhs_mod = np.empty(n), np.empty(n)
    upper_mod[0], rhs_mod[0] = upper[0] / diagonal[0], rhs[0] / diagonal[0]
    for i in range(1, n):
        pivot = diagonal[i] - lower[i] * upper_mod[i - 1]
        upper_mod[i] = upper[i] / pivot
        rhs_mod[i] = (rhs[i] - lower[i] * rhs_mod[i - 1]) / pivot
    solution = np.empty(n)
    solution[-1] = rhs_mod[-1]
    for i in range(n - 2, -1, -1):
        solution[i] = rhs_mod[i] - upper_mod[i] * solution[i + 1]
    return solution


def first_passage(growth, drift, noise, threshold_u, n_grid=1201):
    """Exit statistics of ``du = (growth*u + drift) dt + noise dW`` from ``(-threshold_u, threshold_u)``.

    The process starts at ``u = 0``. The backward equations for the probability of exit
    through the upper boundary and for the mean exit times are solved by central finite
    differences on ``n_grid`` points.

    Returns
    -------
    p_upper : float
        Probability of leaving through ``+threshold_u``.
    mean_time : float
        Mean exit time.
    mean_time_upper : float
        Mean exit time of the paths that leave through ``+threshold_u``.
    """
    u = np.linspace(-threshold_u, threshold_u, n_grid)
    h = u[1] - u[0]
    velocity = growth * u + drift
    lower = noise ** 2 / (2 * h * h) - velocity / (2 * h)
    upper = noise ** 2 / (2 * h * h) + velocity / (2 * h)
    diagonal = np.full(n_grid, -(noise ** 2) / (h * h))
    lower[[0, -1]], upper[[0, -1]], diagonal[[0, -1]] = 0.0, 0.0, 1.0

    def solve(interior, left=0.0, right=0.0):
        rhs = np.asarray(interior, dtype=float).copy()
        rhs[0], rhs[-1] = left, right
        return _solve_tridiagonal(lower, diagonal, upper, rhs)

    p_upper = solve(np.zeros(n_grid), right=1.0)
    mean_time = solve(-np.ones(n_grid))
    weighted_time = solve(-p_upper)
    mid = n_grid // 2
    return p_upper[mid], mean_time[mid], weighted_time[mid] / p_upper[mid]


def decision_statistics(jll, beta, coherence, i0=c.I0, jlr=c.REFERENCE_JLR, threshold=c.THRESHOLD,
                        sigma_noise=None):
    """Accuracy and mean decision times predicted by the reduced model.

    Returns
    -------
    dict
        ``accuracy`` (probability that population 1 wins), ``mean_time`` and
        ``mean_time_correct`` (ms, without non-decision time).
    """
    model = reduced_model(jll, beta, i0, jlr, threshold, sigma_noise)
    p_upper, mean_time, mean_time_upper = first_passage(
        model["lambda"], model["drift_per_coherence"] * coherence, model["noise_u"], model["threshold_u"])
    return {"accuracy": p_upper, "mean_time": 1000 * mean_time, "mean_time_correct": 1000 * mean_time_upper}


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
