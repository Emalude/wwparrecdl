# Experiments

Experiments on whether `jll` (self-excitation) and `beta` (background-current modulation) can be told apart from behaviour. Results and their interpretation are in [NOTES.md](NOTES.md).

Install the dependencies with `pip install -e ".[recovery,experiments]"` from the repository root. Outputs are written to `results/`. The package versions used for the committed results are in [requirements.txt](requirements.txt).

| Script | Question | Run time (10 cores) | Outputs in `results/` |
|---|---|---|---|
| `timestep_convergence.py` | Does behaviour depend on the integration step? | 1 min | `timestep_convergence.csv` |
| `ridge_validation.py` | Do points on the theoretical iso-λ ridge behave alike across coherences? | 10 s | `ridge_validation{tag}.csv`, `.png` |
| `corrected_ridge.py` | Is there a ridge, calibrated on behaviour, along which the model is degenerate? | 3 min at a 1 ms step | `corrected_ridge{tag}_calibration.csv`, `_validation.csv`, `_summary.csv`, `.png` |
| `recovery_scaling.py` | How well does the network recover each parameter, and how much do target scaling and the `jll`–`beta` trade-off matter? | 8 min per dataset to simulate, 3 min to train | `recovery/*.npz` (cached datasets), `recovery_r2.csv`, `recovery_summary.csv` |

## Reproducing the committed results

```bash
make experiments
```

runs every command below, in about an hour:

```bash
python experiments/timestep_convergence.py
python experiments/ridge_validation.py --threshold 15 --tag _thr15
python experiments/ridge_validation.py --threshold 10 --tag _thr10
python experiments/corrected_ridge.py --threshold 15 --tag _thr15
python experiments/corrected_ridge.py --threshold 10 --tag _thr10
python experiments/corrected_ridge.py --threshold 15 --dt 0.25 --tag _thr15_dt025
python experiments/recovery_scaling.py simulate
python experiments/recovery_scaling.py train
```

`recovery_scaling.py simulate` skips datasets already cached in `results/recovery/`; delete a file to regenerate it.

All seeds are fixed and the random stream is the same on every platform, so results should be reproduced exactly or, on a platform whose C math library rounds differently, to within a few trials.
