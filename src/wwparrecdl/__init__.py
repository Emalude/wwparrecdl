"""wwparrecdl: simulation and parameter recovery for the reduced Wong & Wang decision model.

Submodules
----------
constants
    Model constants and priors.
features
    Summary statistics of choices and reaction times.
datasets
    Generation of parameter-recovery datasets.
theory
    Fixed points and normal-form quantities of the noiseless model.
reference
    Readable pure-Python implementation of one trial.
recovery
    Neural-network parameter recovery. Requires PyTorch, so it is not imported here.
"""
from importlib.metadata import PackageNotFoundError, version

from . import constants, datasets, features, reference, theory
from ._simulator import RATE_NAMES, resting_state, simulate_trials

try:
    __version__ = version("wwparrecdl")
except PackageNotFoundError:  # running from a source tree that was not installed
    __version__ = "unknown"

__all__ = ["RATE_NAMES", "constants", "datasets", "features", "reference", "resting_state",
           "simulate_trials", "theory", "__version__"]
