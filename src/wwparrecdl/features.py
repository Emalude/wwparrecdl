"""Summary statistics of simulated choices and reaction times.

A dataset of ``n_trials`` trials is reduced to the 14 features of
:data:`FEATURE_NAMES`. The recovery network uses 13 of them: the non-decision rate is
used only to filter samples (see :func:`wwparrecdl.recovery.prepare_data`).
"""
import numpy as np

#: Reaction-time quantiles (percent) computed for correct and for error trials.
RT_PERCENTILES = (10, 30, 50, 70, 90)

#: Reaction-time features are divided by this value (ms) so they are of order 1.
RT_SCALE = 3000.0

#: Value of a feature that cannot be computed (for example error quantiles with no errors).
MISSING = -1.0

FEATURE_NAMES = (
    "accuracy", "nondecision_rate", "mean_rt_correct", "mean_rt_error",
    *(f"rt_q{p}_correct" for p in RT_PERCENTILES),
    *(f"rt_q{p}_error" for p in RT_PERCENTILES),
)


#: Trial-averaged firing rates (Hz) computed by :func:`rate_features`.
RATE_FEATURE_NAMES = ("early_rate_pop1", "early_rate_pop2", "winner_rate_at_decision", "loser_rate_at_decision")


def accuracy(choices):
    """Fraction of correct choices among decided trials (NaN if there are none).

    ``choices`` uses the simulator's coding: 1 correct, 0 error, -1 no decision.
    """
    choices = np.asarray(choices)
    decided = (choices != -1).sum()
    return (choices == 1).sum() / decided if decided else np.nan


def nondecision_rate(choices):
    """Fraction of trials in which neither population reached the threshold."""
    return float((np.asarray(choices) == -1).mean())


def summary_features(times, choices):
    """Compute the 14 summary features of one set of trials.

    Parameters
    ----------
    times : array_like of int, shape (n_trials,)
        Reaction times in ms, as returned by the simulator.
    choices : array_like of int, shape (n_trials,)
        1 correct, 0 error, -1 no decision.

    Returns
    -------
    ndarray of float, shape (14,)
        Features ordered as :data:`FEATURE_NAMES`. Reaction times are divided by
        :data:`RT_SCALE`. Features that cannot be computed are :data:`MISSING`: accuracy
        with no decided trial, and reaction-time features of an empty class. Quantiles
        are also missing when 95% or more of the trials are non-decisions.
    """
    times, choices = np.asarray(times), np.asarray(choices)
    if times.shape != choices.shape or times.ndim != 1:
        raise ValueError("times and choices must be 1-D arrays of the same length")
    correct, error = choices == 1, choices == 0
    decided = correct.sum() + error.sum()
    nondecision = (choices == -1).sum() / len(choices)

    features = [correct.sum() / decided if decided else MISSING, nondecision]
    for mask in (correct, error):
        features.append(times[mask].mean() / RT_SCALE if mask.any() else MISSING)
    for mask in (correct, error):
        if nondecision < 0.95 and mask.any():
            features.extend(np.percentile(times[mask], RT_PERCENTILES) / RT_SCALE)
        else:
            features.extend([MISSING] * len(RT_PERCENTILES))
    return np.array(features, dtype=float)


def dataset_features(times, choices):
    """Apply :func:`summary_features` to each row of ``(n_samples, n_trials)`` arrays."""
    times, choices = np.asarray(times), np.asarray(choices)
    if times.shape != choices.shape or times.ndim != 2:
        raise ValueError("times and choices must be 2-D arrays of the same shape")
    return np.stack([summary_features(t, c) for t, c in zip(times, choices)])


def rate_features(rates, choices):
    """Trial-averaged firing rates of one set of trials.

    Parameters
    ----------
    rates : dict of ndarray
        Per-trial rates returned by ``simulate_trials(record_rates=True)``.
    choices : array_like of int, shape (n_trials,)
        1 correct, 0 error, -1 no decision.

    Returns
    -------
    ndarray of float, shape (4,)
        Ordered as :data:`RATE_FEATURE_NAMES`: the mean rate of each population over the
        first 100 ms after stimulus onset, averaged over all trials, and the rates of the
        winning and losing populations at the decision, averaged over decided trials.
        Rates that cannot be computed are :data:`MISSING`.
    """
    decided = np.asarray(choices) != -1

    def mean(values, mask=None):
        values = np.asarray(values)[mask] if mask is not None else np.asarray(values)
        values = values[np.isfinite(values)]
        return values.mean() if len(values) else MISSING

    return np.array([mean(rates["pop1_mean_first_100ms"]), mean(rates["pop2_mean_first_100ms"]),
                     mean(rates["winner_at_decision"], decided), mean(rates["loser_at_decision"], decided)])
