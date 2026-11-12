"""Parameter recovery with a multilayer perceptron (requires PyTorch).

The network regresses model parameters from the summary features of
:mod:`wwparrecdl.features`. Install the optional dependency with
``pip install "wwparrecdl[recovery]"``.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import constants as c
from .features import FEATURE_NAMES

#: Hyperparameters selected by the thesis's hyperparameter search (Chapter 4).
THESIS_HYPERPARAMETERS = {
    "hidden": (128, 128, 256), "lr": 0.000496637, "momentum": 0.795967, "batch_size": 50, "epochs": 50,
}

#: The non-decision time (ms) is divided by this value before training, as in the thesis.
NDT_SCALE = 500.0

SCALINGS = ("none", "targets", "both")


class PRNet(nn.Module):
    """Multilayer perceptron with three hidden ReLU layers.

    Parameters
    ----------
    input_size : int
        Number of input features.
    l1, l2, l3 : int
        Widths of the hidden layers.
    output_size : int
        Number of parameters to recover.
    """

    def __init__(self, input_size, l1, l2, l3, output_size):
        super().__init__()
        self.input_size = input_size
        self.fc1 = nn.Linear(input_size, l1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(l1, l2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(l2, l3)
        self.relu3 = nn.ReLU()
        self.output = nn.Linear(l3, output_size)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.relu3(self.fc3(x))
        return self.output(x)


@dataclass
class RecoveryData:
    """Train/test split prepared by :func:`prepare_data`.

    ``x_*`` and ``y_*`` are what the network sees (scaled as requested). ``y_test_raw``
    holds the test targets before standardisation, and ``y_mean``/``y_sd`` undo it.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    y_test_raw: np.ndarray
    y_mean: np.ndarray
    y_sd: np.ndarray
    parameter_names: tuple
    feature_names: tuple
    n_kept: int

    def unscale(self, predictions):
        """Map network outputs back to the units of ``y_test_raw``."""
        return np.asarray(predictions, dtype=float) * self.y_sd + self.y_mean


def prepare_data(features, parameters, *, outputs=None, scaling="both", train_fraction=0.8,
                 max_accuracy=0.999, max_nondecision=0.2):
    """Filter a dataset, select inputs and targets, split and scale it.

    Parameters
    ----------
    features : ndarray, shape (n_samples, 14)
        Columns ordered as ``features.FEATURE_NAMES``.
    parameters : ndarray, shape (n_samples, 4)
        Columns ordered as ``constants.PARAMETER_NAMES``.
    outputs : sequence of str, optional
        Parameters to recover. Default: all four. Leave out parameters that were fixed
        when the dataset was generated.
    scaling : {"both", "targets", "none"}
        ``"both"`` z-scores inputs and targets, ``"targets"`` only the targets, and
        ``"none"`` reproduces the thesis. Statistics come from the training split.
        Without target scaling the loss is dominated by the widest parameter.
    train_fraction : float
        Fraction of the kept samples used for training; the split is not shuffled.
    max_accuracy, max_nondecision : float
        Samples at or above either value are dropped: their features carry little
        information (ceiling accuracy) or rest on few decided trials.

    Returns
    -------
    RecoveryData
    """
    if scaling not in SCALINGS:
        raise ValueError(f"scaling must be one of {SCALINGS}, got {scaling!r}")
    features, parameters = np.asarray(features, dtype=float), np.asarray(parameters, dtype=float)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"features must have shape (n_samples, {len(FEATURE_NAMES)})")
    if parameters.shape != (len(features), len(c.PARAMETER_NAMES)):
        raise ValueError(f"parameters must have shape ({len(features)}, {len(c.PARAMETER_NAMES)})")
    outputs = tuple(c.PARAMETER_NAMES if outputs is None else outputs)
    unknown = set(outputs) - set(c.PARAMETER_NAMES)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; expected names from {c.PARAMETER_NAMES}")

    accuracy_col, nondecision_col = FEATURE_NAMES.index("accuracy"), FEATURE_NAMES.index("nondecision_rate")
    keep = (features[:, accuracy_col] < max_accuracy) & (features[:, nondecision_col] < max_nondecision)
    x = np.delete(features[keep], nondecision_col, axis=1)
    y = parameters[keep][:, [c.PARAMETER_NAMES.index(name) for name in outputs]].copy()
    if "ndt" in outputs:
        y[:, outputs.index("ndt")] /= NDT_SCALE

    n_train = int(train_fraction * len(x))
    if n_train < 1 or n_train >= len(x):
        raise ValueError(f"{len(x)} samples left after filtering: too few to split")
    if scaling == "none":
        y_mean, y_sd = np.zeros(len(outputs)), np.ones(len(outputs))
        y_scaled = y
    else:
        y_mean, y_sd = y[:n_train].mean(0), y[:n_train].std(0)
        y_scaled = (y - y_mean) / y_sd
    if scaling == "both":
        x = (x - x[:n_train].mean(0)) / x[:n_train].std(0)

    return RecoveryData(
        x_train=x[:n_train], y_train=y_scaled[:n_train], x_test=x[n_train:], y_test=y_scaled[n_train:],
        y_test_raw=y[n_train:], y_mean=y_mean, y_sd=y_sd, parameter_names=outputs,
        feature_names=tuple(name for name in FEATURE_NAMES if name != "nondecision_rate"), n_kept=int(keep.sum()),
    )


def train_network(x_train, y_train, *, hidden=THESIS_HYPERPARAMETERS["hidden"], lr=THESIS_HYPERPARAMETERS["lr"],
                  momentum=THESIS_HYPERPARAMETERS["momentum"], batch_size=THESIS_HYPERPARAMETERS["batch_size"],
                  epochs=THESIS_HYPERPARAMETERS["epochs"], seed=0, device="cpu", verbose=False):
    """Train a :class:`PRNet` with RMSprop on the mean squared error.

    ``seed`` fixes the weight initialisation and the order of the mini-batches.
    Returns the trained network in evaluation mode.
    """
    torch.manual_seed(seed)
    x = torch.as_tensor(np.asarray(x_train), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(y_train), dtype=torch.float32, device=device)
    model = PRNet(x.shape[1], *hidden, y.shape[1]).to(device)
    optimiser = torch.optim.RMSprop(model.parameters(), lr=lr, momentum=momentum)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        total = 0.0
        for index in torch.randperm(len(x), generator=generator).split(batch_size):
            optimiser.zero_grad()
            loss = nn.functional.mse_loss(model(x[index]), y[index])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(index)
        if verbose:
            print(f"epoch {epoch + 1:3d}/{epochs}  training loss {total / len(x):.5f}", flush=True)
    return model.eval()


def predict(model, x):
    """Network outputs for inputs ``x`` as a float64 array."""
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)).cpu().numpy().astype(float)


def r2_scores(predictions, targets):
    """Per-parameter recovery scores.

    Returns
    -------
    pearson : ndarray
        Squared Pearson correlation between predictions and targets, the score reported
        in the thesis. It ignores bias and scale errors.
    determination : ndarray
        Coefficient of determination ``1 - SS_res / SS_tot``, which does not.
    """
    predictions, targets = np.asarray(predictions, dtype=float), np.asarray(targets, dtype=float)
    pearson = np.array([np.corrcoef(predictions[:, k], targets[:, k])[0, 1] ** 2 for k in range(targets.shape[1])])
    determination = 1 - ((predictions - targets) ** 2).sum(0) / ((targets - targets.mean(0)) ** 2).sum(0)
    return pearson, determination


def evaluate(model, data):
    """Recovery scores of ``model`` on the test split of ``data``.

    Returns a dict mapping each parameter name to ``{"r2_pearson", "r2_determination"}``.
    """
    pearson, determination = r2_scores(data.unscale(predict(model, data.x_test)), data.y_test_raw)
    return {name: {"r2_pearson": float(p), "r2_determination": float(r)}
            for name, p, r in zip(data.parameter_names, pearson, determination)}
