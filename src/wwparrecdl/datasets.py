"""Generate, save and load parameter-recovery datasets.

A dataset pairs parameter sets drawn from the priors with the summary features of the
trials simulated for each of them.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import constants as c
from ._simulator import simulate_trials
from .features import FEATURE_NAMES, RATE_FEATURE_NAMES, rate_features, summary_features


def sample_prior(n_samples, rng, fixed=None):
    """Draw parameter sets from the uniform priors in ``constants.PRIORS``.

    Parameters
    ----------
    n_samples : int
    rng : numpy.random.Generator
    fixed : dict, optional
        Parameters to hold at a fixed value instead, for example ``{"beta": 1.0}``.
        The other parameters get the same draws as without ``fixed``.

    Returns
    -------
    ndarray of float, shape (n_samples, 4)
        Columns ordered as ``constants.PARAMETER_NAMES``: jll, jlr, ndt, beta.
    """
    fixed = dict(fixed or {})
    unknown = set(fixed) - set(c.PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; expected names from {c.PARAMETER_NAMES}")
    columns = []
    for name in c.PARAMETER_NAMES:
        draws = rng.uniform(*c.PRIORS[name], n_samples)
        columns.append(np.full(n_samples, float(fixed[name])) if name in fixed else draws)
    return np.column_stack(columns)


def simulate_features(parameters, n_trials, coherence, *, seeds, workers=1, **settings):
    """Simulate each parameter set and return its summary features.

    Parameters
    ----------
    parameters : ndarray, shape (n_samples, 4)
        Columns ordered as ``constants.PARAMETER_NAMES``.
    n_trials : int
        Trials per parameter set.
    coherence : float
        Motion coherence as a fraction.
    seeds : sequence, length n_samples
        Seed of each sample: integers or ``numpy.random.SeedSequence`` objects. Results
        do not depend on ``workers``.
    workers : int
        Number of threads. The simulator releases the GIL, so threads run in parallel.
    **settings
        Other keyword arguments of :func:`wwparrecdl.simulate_trials`, such as
        ``threshold``, ``i0``, ``sigma_noise`` or ``dt``.

    Returns
    -------
    ndarray of float, shape (n_samples, 14)
        Features ordered as ``features.FEATURE_NAMES``.
    """
    parameters = np.asarray(parameters, dtype=float)
    if parameters.ndim != 2 or parameters.shape[1] != len(c.PARAMETER_NAMES):
        raise ValueError(f"parameters must have shape (n_samples, {len(c.PARAMETER_NAMES)})")
    if len(seeds) != len(parameters):
        raise ValueError("seeds must have one entry per parameter set")

    def one_sample(job):
        (jll, jlr, ndt, beta), seed = job
        times, choices = simulate_trials(jll, jlr, beta, coherence, n_trials, ndt=ndt, seed=seed, **settings)
        return summary_features(times, choices)

    jobs = list(zip(parameters, seeds))
    if workers <= 1:
        rows = [one_sample(job) for job in jobs]
    else:
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one_sample, jobs))
    return np.array(rows).reshape(len(jobs), len(FEATURE_NAMES))


def simulate_design_features(parameters, coherences, trial_counts, *, seeds, workers=1, with_rates=False,
                             **settings):
    """Summary features of each parameter set under a grid of experimental designs.

    For every parameter set and coherence, ``max(trial_counts)`` trials are simulated once
    and the features are computed from the first ``n`` trials for each ``n`` in
    ``trial_counts``. Designs with fewer trials are therefore nested in larger ones.

    Parameters
    ----------
    parameters : ndarray, shape (n_samples, 4)
        Columns ordered as ``constants.PARAMETER_NAMES``.
    coherences : sequence of float
        Motion coherences as fractions.
    trial_counts : sequence of int
        Numbers of trials per coherence.
    seeds : sequence of numpy.random.SeedSequence, length n_samples
        Seed of each sample; each coherence uses a child of it.
    workers, **settings
        As in :func:`simulate_features`. In addition, a setting may be an array with one
        value per parameter set, for example ``threshold=thresholds``.
    with_rates : bool
        Also return trial-averaged firing rates. The simulated trials are the same.

    Returns
    -------
    features : ndarray of float32, shape (n_samples, len(coherences), len(trial_counts), 14)
        Features ordered as ``features.FEATURE_NAMES``.
    rates : ndarray of float32, shape (n_samples, len(coherences), len(trial_counts), 4)
        Only if ``with_rates``: rates ordered as ``features.RATE_FEATURE_NAMES``.
    """
    parameters = np.asarray(parameters, dtype=float)
    if parameters.ndim != 2 or parameters.shape[1] != len(c.PARAMETER_NAMES):
        raise ValueError(f"parameters must have shape (n_samples, {len(c.PARAMETER_NAMES)})")
    if len(seeds) != len(parameters):
        raise ValueError("seeds must have one entry per parameter set")
    trial_counts = [int(n) for n in trial_counts]
    n_max = max(trial_counts)
    per_sample = {key: np.asarray(value, dtype=float) for key, value in settings.items() if np.ndim(value) == 1}
    shared = {key: value for key, value in settings.items() if key not in per_sample}
    for key, value in per_sample.items():
        if len(value) != len(parameters):
            raise ValueError(f"{key} must be a scalar or have one value per parameter set")
    n_columns = len(FEATURE_NAMES) + (len(RATE_FEATURE_NAMES) if with_rates else 0)

    def one_sample(job):
        index, (jll, jlr, ndt, beta), seed = job
        own = {key: float(value[index]) for key, value in per_sample.items()}
        out = np.empty((len(coherences), len(trial_counts), n_columns), dtype=np.float32)
        for i, (coherence, child) in enumerate(zip(coherences, seed.spawn(len(coherences)))):
            result = simulate_trials(jll, jlr, beta, coherence, n_max, ndt=ndt, seed=child, record_rates=with_rates,
                                     **shared, **own)
            times, choices = result[:2]
            for k, n in enumerate(trial_counts):
                out[i, k, :len(FEATURE_NAMES)] = summary_features(times[:n], choices[:n])
                if with_rates:
                    prefix = {name: values[:n] for name, values in result[2].items()}
                    out[i, k, len(FEATURE_NAMES):] = rate_features(prefix, choices[:n])
        return out

    jobs = list(zip(range(len(parameters)), parameters, seeds))
    if workers <= 1:
        rows = [one_sample(job) for job in jobs]
    else:
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one_sample, jobs))
    out = np.array(rows, dtype=np.float32).reshape(len(jobs), len(coherences), len(trial_counts), n_columns)
    if with_rates:
        return out[..., :len(FEATURE_NAMES)], out[..., len(FEATURE_NAMES):]
    return out


def generate_dataset(n_samples=5000, n_trials=10000, coherence=0.15, *, seed=0, fixed=None, workers=1,
                     **settings):
    """Draw parameter sets from the priors and simulate their summary features.

    All randomness derives from ``seed``: its first child seed draws the parameters and
    each sample's trials use a child seed of their own. The result is the same on every
    platform, whatever ``workers`` is.

    Parameters
    ----------
    n_samples, n_trials, coherence
        Number of parameter sets, trials per set, and motion coherence as a fraction.
    seed : int
        Master seed.
    fixed : dict, optional
        Parameters held fixed instead of drawn, as in :func:`sample_prior`.
    workers, **settings
        As in :func:`simulate_features`.

    Returns
    -------
    dict
        ``parameters`` (n_samples, 4), ``features`` (n_samples, 14), and the settings used:
        ``parameter_names``, ``feature_names``, ``n_trials``, ``coherence``, ``seed``,
        ``fixed`` (a list of ``name=value`` strings) and every entry of ``settings``.
    """
    children = np.random.SeedSequence(seed).spawn(n_samples + 1)
    parameters = sample_prior(n_samples, np.random.default_rng(children[0]), fixed)
    features = simulate_features(parameters, n_trials, coherence, seeds=children[1:], workers=workers,
                                 **settings)
    return {
        "parameters": parameters, "features": features,
        "parameter_names": np.array(c.PARAMETER_NAMES), "feature_names": np.array(FEATURE_NAMES),
        "n_trials": n_trials, "coherence": coherence, "seed": seed,
        "fixed": np.array([f"{k}={v}" for k, v in (fixed or {}).items()], dtype=str),
        **settings,
    }


def save_dataset(path, dataset):
    """Save a dataset dictionary as a compressed ``.npz`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dataset)


def load_dataset(path):
    """Load ``parameters`` and ``features`` (and any stored settings) from an ``.npz`` file."""
    with np.load(path) as data:
        dataset = {key: data[key] for key in data.files}
    missing = {"parameters", "features"} - set(dataset)
    if missing:
        raise KeyError(f"{path} lacks {sorted(missing)}")
    return dataset
