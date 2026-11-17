# Experiments

Experiments on whether `jll` (self-excitation) and `beta` (background-current modulation) can be told apart from behaviour. Results and their interpretation are in [NOTES.md](NOTES.md).

Install the dependencies with `pip install -e ".[recovery,inference,experiments]"` from the repository root. Outputs are written to `results/`. The package versions used for the committed results are in [requirements.txt](requirements.txt).

| Script | Question | Run time (10 cores) | Outputs in `results/` |
|---|---|---|---|
| `timestep_convergence.py` | Does behaviour depend on the integration step? | 1 min | `timestep_convergence.csv` |
| `ridge_validation.py` | Do points on the theoretical iso-λ ridge behave alike across coherences? | 10 s | `ridge_validation{tag}.csv`, `.png` |
| `corrected_ridge.py` | Is there a ridge, calibrated on behaviour, along which the model is degenerate? | 3 min at a 1 ms step | `corrected_ridge{tag}_calibration.csv`, `_validation.csv`, `_summary.csv`, `.png` |
| `recovery_scaling.py` | How well does the network recover each parameter, and how much do target scaling and the `jll`–`beta` trade-off matter? | 8 min per dataset to simulate, 3 min to train | `recovery/*.npz` (cached datasets), `recovery_r2.csv`, `recovery_summary.csv` |
| `theory_ridge.py` | Does the theory predict the ridge and the way coherence breaks it? Needs the outputs of `corrected_ridge.py`. | 1 min | `theory_ridge.csv`, `theory_anchor.csv`, `theory_divergence.csv`, `theory_ridge.png` |
| `design_bank.py` | Simulates 50,000 parameter sets at six coherences and five trial counts, for the design study. | 25 min per threshold | `design/bank_thr{15,10}.npz` (not committed: 30 MB each) |
| `posterior_design.py` | Which experimental designs identify `jll` and `beta`? Trains a posterior estimator per design on the bank. | 40 min | `design/posterior_design.csv`, `design/posterior_anchor.npz`, `posterior_design.png` |
| `threshold_design.py` | Does a speed–accuracy manipulation identify `jll` when the two thresholds are unknown? Simulates its own bank with random thresholds, then fits posteriors. | 50 min to simulate, 40 min to fit | `design/bank_thresholds.npz` (not committed: 60 MB), `design/threshold_design.csv`, `design/threshold_separation.csv`, `threshold_design.png` |
| `neural_design.py` | Do firing rates identify `jll`, and does that survive an unknown gain or an unknown threshold? Simulates two banks with firing rates, then fits posteriors. | 40 min to simulate, 50 min to fit | `design/bank_rates_{fixed,random}.npz` (not committed: 25 MB each), `design/neural_design.csv`, `design/neural_anchor.npz`, `neural_design.png` |
| `neural_checks.py` | Does the firing-rate result survive a less idealised measurement (unknown gain and offset, overdispersed counts), and have the unknown-gain estimators converged? Needs the banks of `neural_design.py`, and part 1 of them for the budget stage. | 30 min (`realism`), 40 min to simulate part 1 and 60 min to fit (`budget`) | `design/neural_checks_realism.csv`, `design/neural_checks_budget.csv` |
| `roitman_behaviour.py` | Real data: what does the behaviour of the monkeys of Roitman & Shadlen (2002) say about the parameters, and does the model fit it? Downloads the trials (6,149, redistributed with PyDDM) to `data/roitman/`. | 30 min to simulate, 10 min to fit, 25 min to diagnose | `roitman/posterior_summary.csv`, `predictive_check.csv`, `posterior_samples.npz`, `closest_sets.csv`, `closest_fit.csv`, `roitman_behaviour.png` |
| `steinemann_lip.py` | Real data with firing rates: do the LIP rates of the monkeys of Steinemann et al. (2024) narrow the range of `jll` that their behaviour leaves open? Downloads the recordings (814 MB, Zenodo record 13207505) to `data/steinemann/`; unpacking needs `bsdtar`. | 10 min to download and extract, 15 min to simulate, 2 min to analyse, 60 min for the posterior estimators | `steinemann/sessions.csv`, `closest_sets.csv`, `rate_profiles.csv`, `synthetic_check.csv`, `posterior_summary.csv`, `posterior_predictive.csv`, `steinemann_lip.png` |
| `estimator_checks.py` | Are the posterior estimators, not the data, the limit? Retrains three key designs with fewer simulations and several seeds. Needs all three banks. | 15 min | `design/estimator_checks.csv` |

## Reproducing the committed results

```bash
make experiments
```

runs every command below, in about ten and a half hours (the last seven need an internet connection the first time, to download the monkeys' data):

```bash
python experiments/timestep_convergence.py
python experiments/ridge_validation.py --threshold 15 --tag _thr15
python experiments/ridge_validation.py --threshold 10 --tag _thr10
python experiments/corrected_ridge.py --threshold 15 --tag _thr15
python experiments/corrected_ridge.py --threshold 10 --tag _thr10
python experiments/corrected_ridge.py --threshold 15 --dt 0.25 --tag _thr15_dt025
python experiments/recovery_scaling.py simulate
python experiments/recovery_scaling.py train
python experiments/theory_ridge.py
python experiments/design_bank.py --threshold 15
python experiments/design_bank.py --threshold 10
python experiments/posterior_design.py
python experiments/threshold_design.py simulate
python experiments/threshold_design.py fit
python experiments/estimator_checks.py
python experiments/neural_design.py simulate
python experiments/neural_design.py fit
python experiments/neural_checks.py realism
python experiments/neural_design.py simulate --part 1
python experiments/neural_checks.py budget
python experiments/roitman_behaviour.py simulate
python experiments/roitman_behaviour.py fit
python experiments/roitman_behaviour.py diagnose
python experiments/steinemann_lip.py extract
python experiments/steinemann_lip.py simulate
python experiments/steinemann_lip.py analyse
python experiments/steinemann_lip.py posterior
```

`recovery_scaling.py simulate` skips datasets already cached in `results/recovery/`; delete a file to regenerate it.

All seeds are fixed and the random stream is the same on every platform, so results should be reproduced exactly or, on a platform whose C math library rounds differently, to within a few trials.
