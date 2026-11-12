"""Amortised posterior estimation for box-bounded parameters (requires ``sbi``).

A conditional normalising flow is trained on simulated pairs of parameters and data
(neural posterior estimation). The density is estimated for the logit of each parameter
scaled to its prior range, so every posterior sample lies inside the prior box.

Install the optional dependency with ``pip install "wwparrecdl[inference]"``.
"""
import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn


class Posterior:
    """Posterior estimator returned by :func:`fit_posterior`.

    Attributes
    ----------
    low, high : ndarray
        Bounds of the parameters.
    epochs : int
        Number of training epochs.
    n_inputs : int
        Number of data features used (constant features are dropped).
    """

    def __init__(self, estimator, low, high, x_mean, x_sd, x_keep, epochs):
        self._estimator = estimator
        self.low, self.high = low, high
        self._x_mean, self._x_sd, self._x_keep = x_mean, x_sd, x_keep
        self.epochs = epochs
        self.n_inputs = int(np.sum(x_keep))

    def _condition(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return torch.tensor((x[:, self._x_keep] - self._x_mean) / self._x_sd, dtype=torch.float32)

    def sample(self, x, n_samples):
        """Draw posterior samples for each row of ``x``.

        Returns an array of shape ``(n_samples, len(x), n_parameters)``.
        """
        with torch.no_grad():
            u = self._estimator.sample((n_samples,), condition=self._condition(x)).numpy().astype(float)
        return self.low + (self.high - self.low) / (1 + np.exp(-u))

    def log_prob(self, theta, x):
        """Log posterior density of ``theta`` given each row of ``x``.

        ``theta`` has shape ``(len(x), n_parameters)`` or ``(n, len(x), n_parameters)``;
        the result has shape ``(len(x),)`` or ``(n, len(x))``. Densities are per unit of
        the parameters, not of their logits.
        """
        theta = np.asarray(theta, dtype=float)
        unit = _to_unit(theta, self.low, self.high)
        u = torch.tensor(np.log(unit / (1 - unit)), dtype=torch.float32)
        with torch.no_grad():
            log_prob = self._estimator.log_prob(u if u.ndim == 3 else u.unsqueeze(0), condition=self._condition(x))
        log_prob = log_prob.numpy().astype(float) - np.log((self.high - self.low) * unit * (1 - unit)).sum(-1)
        return log_prob if theta.ndim == 3 else log_prob[0]


def _to_unit(theta, low, high):
    return np.clip((theta - low) / (high - low), 1e-6, 1 - 1e-6)


def fit_posterior(theta, x, low, high, *, seed=0, max_epochs=400, patience=20, batch_size=256,
                  hidden_features=64, num_transforms=5):
    """Train a neural posterior estimator on simulations.

    Parameters
    ----------
    theta : ndarray, shape (n_simulations, n_parameters)
        Parameters, drawn from the prior, that generated ``x``.
    x : ndarray, shape (n_simulations, n_features)
        Simulated data. Features are standardised and constant ones are dropped.
    low, high : array_like, shape (n_parameters,)
        Bounds of the prior box.
    seed : int
        Seed of the weight initialisation, the batch order and the validation split.
    max_epochs, patience : int
        Training stops when the validation loss has not improved for ``patience``
        epochs, or after ``max_epochs``.
    batch_size, hidden_features, num_transforms : int
        Mini-batch size and size of the neural spline flow.

    Returns
    -------
    Posterior
    """
    theta, x = np.asarray(theta, dtype=float), np.asarray(x, dtype=float)
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if theta.ndim != 2 or x.ndim != 2 or len(theta) != len(x):
        raise ValueError("theta and x must be 2-D arrays with one row per simulation")
    if low.shape != (theta.shape[1],) or high.shape != low.shape or not (high > low).all():
        raise ValueError("low and high must give one increasing pair of bounds per parameter")
    torch.manual_seed(seed)

    x_mean, x_sd = x.mean(0), x.std(0)
    x_keep = x_sd > 1e-8
    x_mean, x_sd = x_mean[x_keep], x_sd[x_keep]
    unit = _to_unit(theta, low, high)
    u = torch.tensor(np.log(unit / (1 - unit)), dtype=torch.float32)
    x_scaled = torch.tensor((x[:, x_keep] - x_mean) / x_sd, dtype=torch.float32)

    network = posterior_nn(model="nsf", hidden_features=hidden_features, num_transforms=num_transforms,
                           z_score_x="none")
    inference = NPE(density_estimator=network, show_progress_bars=False)
    estimator = inference.append_simulations(u, x_scaled).train(
        training_batch_size=batch_size, stop_after_epochs=patience, max_num_epochs=max_epochs)
    return Posterior(estimator, low, high, x_mean, x_sd, x_keep, inference.summary["epochs_trained"][-1])


def _iqr(values, axis=0):
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=axis)
    return q75 - q25


def posterior_metrics(samples, truth, prior):
    """Summaries of posterior samples for test cases with known parameters.

    Parameters
    ----------
    samples : ndarray, shape (n_samples, n_cases, n_parameters)
    truth : ndarray, shape (n_cases, n_parameters)
    prior : ndarray, shape (n_draws, n_parameters)
        Draws from the prior, against which posterior widths are expressed.

    Returns
    -------
    dict of ndarray, each of shape (n_parameters,)
        ``iqr_ratio``: median posterior interquartile range over the prior's. ``sd_ratio``:
        the same for the standard deviation, which a few samples in the tails of the
        estimated density can inflate. ``r2``: squared correlation between posterior mean
        and true value. ``coverage_50`` and ``coverage_90``: fraction of cases whose true
        value lies in the central 50% and 90% posterior intervals; a calibrated posterior
        gives 0.5 and 0.9.
    """
    mean = samples.mean(0)
    ranks = (samples < truth[None]).mean(0)  # posterior CDF at the true value
    return {
        "iqr_ratio": np.median(_iqr(samples), axis=0) / _iqr(prior),
        "sd_ratio": np.median(samples.std(0), axis=0) / prior.std(0),
        "r2": np.array([np.corrcoef(mean[:, k], truth[:, k])[0, 1] ** 2 for k in range(truth.shape[1])]),
        "coverage_50": ((ranks > 0.25) & (ranks < 0.75)).mean(0),
        "coverage_90": ((ranks > 0.05) & (ranks < 0.95)).mean(0),
    }


def posterior_correlation(samples, i, j):
    """Posterior correlation between parameters ``i`` and ``j`` for each case."""
    centred = samples - samples.mean(0)
    return (centred[:, :, i] * centred[:, :, j]).mean(0) / (samples[:, :, i].std(0) * samples[:, :, j].std(0))


def conditional_iqr(posterior, theta, x, i, j, grid=60):
    """Posterior interquartile range of parameters ``i`` and ``j`` when all others are known.

    For each case (a row of ``theta`` with its data in ``x``) the posterior density is
    evaluated on a ``grid`` x ``grid`` lattice over the prior ranges of the two
    parameters, with the other parameters at their values in ``theta``. Quartiles are
    interpolated from the cumulative marginal of each parameter.

    Returns two arrays of shape ``(len(theta),)``.
    """
    theta = np.asarray(theta, dtype=float)
    axis = (np.arange(grid) + 0.5) / grid
    unit_i, unit_j = (values.ravel() for values in np.meshgrid(axis, axis, indexing="ij"))
    lattice = np.repeat(theta[None], grid * grid, axis=0)
    lattice[:, :, i] = (posterior.low[i] + (posterior.high[i] - posterior.low[i]) * unit_i)[:, None]
    lattice[:, :, j] = (posterior.low[j] + (posterior.high[j] - posterior.low[j]) * unit_j)[:, None]
    log_prob = posterior.log_prob(lattice, x)
    weights = np.exp(log_prob - log_prob.max(0)).reshape(grid, grid, len(theta))
    result = []
    for index, summed_axis in ((i, 1), (j, 0)):
        marginal = weights.sum(summed_axis)
        cumulative = np.cumsum(marginal, axis=0) / marginal.sum(0)
        edges = posterior.low[index] + (posterior.high[index] - posterior.low[index]) * (np.arange(grid) + 1) / grid
        quartiles = np.array([[np.interp(q, cumulative[:, case], edges) for q in (0.25, 0.75)]
                              for case in range(len(theta))])
        result.append(quartiles[:, 1] - quartiles[:, 0])
    return result[0], result[1]
