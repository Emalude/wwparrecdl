# Changelog

## Unreleased

### Added

- **Theory.** `theory.mean_rate` and a `noise_sd` argument on the normal-form functions give the noise-averaged transfer function. `theory.reduced_model`, `theory.first_passage` and `theory.decision_statistics` implement a one-dimensional reduced model of the decision that predicts accuracy and mean decision times.
- **Design grids.** `datasets.simulate_design_features` simulates parameter sets at several coherences and nested trial counts; a setting such as the threshold can differ between parameter sets, and trial-averaged firing rates (`features.rate_features`) can be returned with the behavioural features.
- **Posterior estimation.** `wwparrecdl.inference` (needs `sbi`, installed by the `inference` extra) trains an amortised posterior estimator for box-bounded parameters and summarises its width, calibration and correlations.
- **Experiments.** `theory_ridge.py` (theory against the simulated ridge), `design_bank.py` and `posterior_design.py` (posteriors under 40 single- and two-threshold designs), `threshold_design.py` (a speed–accuracy manipulation with unknown thresholds), `estimator_checks.py` (convergence of the posterior estimators), `neural_design.py` (firing rates measured with spike-count noise), `neural_checks.py` (a less idealised rate measurement, and larger training sets) `roitman_behaviour.py` (the behaviour of the monkeys of Roitman & Shadlen, 2002) and `steinemann_lip.py` (the behaviour and LIP firing rates of the monkeys of Steinemann et al., 2024).

### Changed

- `theory.symmetric_fixed_points` brackets roots on 4,001 grid points instead of 200,001; roots are still refined by bisection.

## 0.3.0 (2026-11-11)

The simulator's numerical scheme was replaced. **Results differ from those of earlier versions**, including the thesis; all experiments were rerun from scratch.

### Changed

- **Random numbers.** The C library's `rand()` is replaced by a NumPy bit generator (PCG64). Seeds give the same stream on every platform, there is no global state, and the simulation loop releases the GIL. `seed` accepts anything `numpy.random.default_rng` does.
- **Noise.** The noise currents are advanced with the exact Ornstein–Uhlenbeck update for the equation of Wong & Wang (2006), giving a stationary standard deviation of `sigma_noise / sqrt(2)` (0.0141 nA) at any step size. The previous Euler update at a 1 ms step gave 0.816 × `sigma_noise` (0.0163 nA).
- **Starting state.** Trials start from the resting state of the network before stimulus onset, with noise currents drawn from their stationary distribution. Previously both gating variables and both noise currents were drawn uniformly from 0 to 0.1, which for the noise currents is several times their stationary standard deviation.
- **Precision.** State is double precision instead of single, and the extension is compiled without fused multiply-add.
- **Time.** `dt` and `max_time` are arguments. Reaction times are floating-point ms and count the step of the crossing in full, so they are one step (1 ms) longer than before.
- **Threshold test.** It is applied to the gating variable directly, which is mathematically the same test as before.
- **Non-decision time prior.** `ndt` is drawn from a continuous uniform distribution on 100 to 500 ms instead of integers.
- **Non-decisions.** A parameter set whose starting state is already at or above the threshold now yields non-decisions, because no choice is driven by the stimulus. Previously such sets produced fast guesses.
- **Dataset generation.** `datasets.generate_dataset` draws parameters with NumPy, gives every sample its own child seed, and runs in threads. The Cython `simulate_dataset`, which drew parameters and trials from one `rand()` stream, is removed.
- **Experiments.** `thesis_config_search.py` is replaced by `recovery_scaling.py`: with a different simulator, matching the thesis configuration is no longer meaningful. The corrected-ridge calibration uses 6.4% coherence, where accuracy is away from ceiling.

### Added

- `resting_state(jll, jlr, beta)` and `theory.noise_sd()`.
- `reference.simulate_trial` now reproduces the fast simulator exactly, and the tests check this.
- `experiments/timestep_convergence.py`.
- Tests of thread safety, of a platform-independent random stream, of the noise statistics and of the starting state (76 tests in total).

## 0.2.0 (2026-11-11)

The repository was restructured into an installable package, and the bugs found while auditing the simulator were fixed. With the threshold set to 15 Hz, the simulator's output for a given seed was identical to that of the original integration loop. This version was not released; its numerics were replaced in 0.3.0.

### Fixed

- **Uninitialised decision threshold.** `wangwong()` read a local `threshold` that was never assigned, so its behaviour was undefined; compiled on macOS it produced no decisions at all. The threshold is now an argument with a default of 15 Hz.
- **Background current.** The simulator's default `I_o` was 0.329 nA; it is now 0.3255 nA, the value in the thesis (Table 4.1).
- **Pure-Python trial.** It drew uniform noise instead of Gaussian noise and used `mu_o = 30` instead of 15. It is now `wwparrecdl.reference.simulate_trial` and agrees statistically with the Cython simulator.
- **Pure-Python sampling script.** `scripts/sampling.py` drew parameters but simulated every sample with the default ones. It is replaced by `scripts/simulate_dataset.py`.
- **Training on unscaled targets.** Targets with very different ranges were fitted with one mean-squared-error loss, which left `jll` almost untrained. Inputs and targets are now z-scored by default (`scaling="both"`); `scaling="none"` reproduces the old behaviour.
- **Training and tuning scripts.** They referenced undefined names (`net`, `DataParallel`), assumed three outputs for four parameters, and the tuning script depended on a Ray Tune API that no longer exists. They are replaced by `scripts/train_recovery.py` and `scripts/tune_recovery.py`.
- **Build.** The extension did not compile with NumPy 2 (`np.int_t` was removed) and the build lacked the NumPy include path.
- **Features.** The feature script stored features in object arrays, with the non-decision rate as a one-element array. Features are now plain float arrays.

### Changed

- **Layout.** Code lives in `src/wwparrecdl/`, tests in `tests/`, and the project is configured in `pyproject.toml`. `pip install -e .` builds the simulator.
- **Simulator API.**

  | Before | Now |
  |---|---|
  | `wwparrecdl.cfast.parrec.wangwong()` | `wwparrecdl.simulate_dataset(n_samples, n_trials, coherence, ...)` |
  | no equivalent | `wwparrecdl.simulate_trials(jll, jlr, beta, coherence, n_trials, ...)` |
  | sample sizes set by editing `DEF` constants and recompiling | arguments |
  | coherence hard-coded to 15 (percent) | `coherence` argument, as a fraction |
  | arrays of shape `(n_samples, 1, n_trials)` | `(n_samples, n_trials)` |
  | seeded from the clock only | optional `seed` argument |

- **Constants** are defined once, in `wwparrecdl.constants`, and read by the simulator, the reference implementation and the theory module.
- **Recovery code.** `wwparrecdl.wwparrecdl` is split into `features`, `datasets` and `recovery`. Importing `wwparrecdl` no longer imports PyTorch or Ray.
- **Datasets** are single `.npz` files holding parameters, features and the settings used, instead of separate `.npy` files in a fixed directory tree.

### Added

- `simulate_trials(record_rates=True)` returns firing rates at the decision and during the first 100 ms.
- `wwparrecdl.theory`: fixed points, normal-form quantities and the iso-λ ridge.
- `wwparrecdl.datasets`: prior sampling, parallel dataset generation, saving and loading.
- `reference.simulate_trial(return_trajectory=True)` returns the time course of a trial.
- `experiments/`: ridge validation, corrected ridge and thesis-configuration search.
- A test suite (60 tests), `docs/model.md`, `CITATION.cff` and a GitHub Actions workflow.

### Removed

- Files left from the project template: the Sphinx skeleton in `doc/`, `.travis.yml`, `appveyor.yml`, `.mailmap`, `.coveragerc`, `due.py`, `version.py` and the template tests.
- Tracked build products: `parrec.c`, `parrec.html`, compiled modules for Linux and Windows (built from 2022 source), `build/`, `__pycache__/` and `egg-info/`.
- `scripts/normalization.py`, which rescaled a parameter (`J_ext`) that is no longer varied.

## 0.1 (2022)

Code accompanying Sicurella & Zhang (2022) and Chapter 4 of the thesis.
