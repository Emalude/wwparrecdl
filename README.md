# wwparrecdl

Simulation and deep-learning parameter recovery for the reduced Wong & Wang (2006) model of perceptual decision making.

The package contains:

- a fast Cython simulator of the two-variable model, extended with a background-current modulation `beta` and a non-decision time `ndt`;
- summary statistics of choices and reaction times, and a multilayer perceptron that recovers model parameters from them;
- the deterministic analysis (fixed points, normal-form quantities) used to study which parameters can be told apart;
- posterior estimation with `sbi`, and the experiments on the `jll`–`beta` identifiability ridge.

The model and its implementation are described in [docs/model.md](docs/model.md).

## Installation

Building the simulator needs a C compiler. From a clone of the repository:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

`dev` installs everything. The smaller options are `pip install -e .` (simulator, features and theory; needs only NumPy), `.[recovery]` (adds PyTorch for the network), `.[inference]` (adds `sbi` for posterior estimation) and `.[experiments]` (adds pandas, matplotlib and SciPy).

Python 3.9 or later is required. After editing `src/wwparrecdl/_simulator.pyx`, run `pip install -e .` again to rebuild it.

## Quick start

```python
from wwparrecdl import simulate_trials, features, theory, constants

# 5,000 trials of the reference parameter set at 15% coherence
times, choices = simulate_trials(jll=0.2609, jlr=0.0497, beta=1.0, coherence=0.15,
                                 n_trials=5000, seed=1)
features.accuracy(choices)                  # fraction correct among decided trials
features.summary_features(times, choices)   # the 14 features used for recovery

# Growth rate of the decision mode at the same point, and reduced-model predictions
theory.normal_form(0.2609, 1.0, constants.I0, noise_sd=theory.noise_sd())["lambda"]   # 2.20 per second
theory.decision_statistics(0.2609, 1.0, coherence=0.15)   # accuracy and mean decision times
```

`choices` is 1 for correct, 0 for error and −1 for a non-decision (no threshold crossing within 2.5 s). `times` is in ms. `seed` accepts anything `numpy.random.default_rng` does, and a given seed gives the same random stream on every platform.

To inspect a single trial, `wwparrecdl.reference.simulate_trial(..., return_trajectory=True)` returns the full time course. It is a readable pure-Python implementation that reproduces the fast simulator exactly, trial for trial.

## Parameter-recovery pipeline

```bash
# 1. Simulate 5,000 parameter sets x 10,000 trials (about 8 minutes on 10 cores)
python scripts/simulate_dataset.py --out data/free.npz

# 2. Train the network and print the test-set R² of each parameter
python scripts/train_recovery.py --data data/free.npz --out-dir data/models/free

# Optional: random search over network hyperparameters
python scripts/tune_recovery.py --data data/free.npz --n-trials 50 --out data/tuning.csv
```

Every script documents its options under `--help`. To hold a parameter fixed, pass for example `--fix beta=1.0` to `simulate_dataset.py`; the training script then recovers the remaining parameters.

`train_recovery.py` z-scores inputs and targets by default. `--scaling none` reproduces the training setup of the thesis, which leaves parameters with a narrow range poorly trained (see [experiments/NOTES.md](experiments/NOTES.md)).

## Repository layout

| Path | Contents |
|---|---|
| `src/wwparrecdl/_simulator.pyx` | Cython simulator: `simulate_trials`, `resting_state` |
| `src/wwparrecdl/constants.py` | Model constants and priors, the single source of truth |
| `src/wwparrecdl/features.py` | Summary statistics |
| `src/wwparrecdl/datasets.py` | Dataset generation in parallel, saving and loading |
| `src/wwparrecdl/recovery.py` | Regression network, data preparation, training and scoring (needs PyTorch) |
| `src/wwparrecdl/inference.py` | Posterior estimation and its diagnostics (needs `sbi`) |
| `src/wwparrecdl/theory.py` | Fixed points, noise-averaged normal form, reduced model of the decision |
| `src/wwparrecdl/reference.py` | Pure-Python single trial with trajectories, identical to the simulator |
| `scripts/` | Command-line pipeline |
| `experiments/` | Identifiability experiments, their results and notes |
| `tests/` | Test suite |
| `docs/model.md` | Model equations and implementation notes |

## Experiments

[experiments/README.md](experiments/README.md) lists the experiments and how to rerun them. [experiments/NOTES.md](experiments/NOTES.md) reports their results.

## Reproducibility

- **Every result derives from fixed seeds.** Random numbers come from NumPy's PCG64 generator, so a seed gives the same random stream on every platform, and results do not depend on the number of threads.
- **Across platforms, results can differ in rare trials** through the last-bit rounding of the C library's `exp` and `log`. The committed results were generated on macOS arm64 with the package versions in [experiments/requirements.txt](experiments/requirements.txt).
- **The simulator is thread-safe** and releases the GIL; `datasets.generate_dataset` runs it in parallel threads.
- **The numerical scheme is documented and checked**: see [docs/model.md](docs/model.md) for the scheme and the time-step convergence check.
- **The simulator differs from the code used for the thesis** (version 0.1), so numbers in the thesis are not expected to be reproduced. [CHANGELOG.md](CHANGELOG.md) lists the differences.
- **Windows is untested.**

## Development

```bash
make test   # pytest
make lint   # ruff
```

Changes are recorded in [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{SZ22,
  title     = {Deep Learning for parameter recovery from a neural mass model of perceptual decision-making},
  author    = {Sicurella, Emanuele and Zhang, Jiaxiang},
  booktitle = {2022 Conference on Cognitive Computational Neuroscience},
  year      = {2022},
  doi       = {10.32470/CCN.2022.1095-0}
}
```

The model is from Wong, K.-F. & Wang, X.-J. (2006). A recurrent network mechanism of time integration in perceptual decisions. *Journal of Neuroscience*, 26(4), 1314–1328.

## License

MIT. See [LICENSE](LICENSE).
