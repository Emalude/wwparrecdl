# Experiment notes

Results of 2026-11-11 and 2026-11-12, generated with version 0.3.0 of the simulator. Earlier results, obtained with the numerics of the thesis code, are superseded; the last section says what changed.

Settings unless stated: `I0` = 0.3255 nA, `jlr` = 0.0497, `ndt` = 0, 1 ms step, threshold 15 Hz. The anchor is the reference point (`jll`, `beta`) = (0.2609, 1.0). RT is the median correct reaction time, and accuracy is computed over decided trials.

## Summary

**What the data can identify**

1. **With a single threshold, no design tested identifies `jll`.** Across six coherence sets and 125 to 2,000 trials per coherence (up to 12,000 trials), the posterior SD of `jll` stays at 0.90 to 1.00 of its prior SD. `beta` narrows to about half its prior, and the two are strongly correlated in the posterior (down to −0.94).
2. **Part of the freedom is absorbed by `jlr` and `ndt`.** If those two are known, six coherences with 2,000 trials each narrow `jll` to 0.34 of its prior, and the coherence range matters: at equal trials, adding a high coherence helps more than adding a low one.
3. **A second threshold breaks the degeneracy.** With trials at both 15 and 10 Hz (thresholds assumed known), `jll` narrows to 0.30 of its prior with six coherences and 2,000 trials per condition. Even 250 trials at one coherence under each threshold (500 trials) does better (0.78) than any single-threshold design.
4. **The posteriors are calibrated.** Central 50% and 90% intervals cover the true value in 46–55% and 89–93% of test cases.

**Why**

5. **Noise explains the tilt of the ridge.** The iso-λ curve of the noise-averaged model predicts the simulated ridge at 15 Hz to within 0.0002 in `beta`; the noiseless curve is off by up to 0.0025.
6. **A two-number reduced model predicts the ridge at both thresholds** to within 0.0005, and predicts accuracy within 0.05 and mean decision time within 6% at the anchor.
7. **It also explains why high coherence helps.** The model's gain changes by a third along the ridge, and low- and high-coherence decisions depend on it differently. The predicted RT differences have the right sign and coherence-dependence, but are 1.3 to 5.5 times too large at 51.2% coherence.

**Direct tests of the ridge**

8. **Points on the noiseless iso-λ ridge do not behave alike.** Between its ends, accuracy differs by up to 3.1 points and RT by up to 18% (14% at 10 Hz). A shift of 0.01 in `beta` off the ridge changes RT by 36% or more.
9. **A ridge calibrated on behaviour is degenerate up to 12.8% coherence** (with `jlr` and `ndt` fixed): choice and RT distributions are statistically indistinguishable with 10,000 trials per coherence.
10. **High coherence separates the points.** At 51.2% coherence, RT on the calibrated ridge differs from the anchor by up to 1.9% at 15 Hz and 5.6% at 10 Hz. Detecting it needs about 2,200 to 5,600 trials per coherence at 15 Hz and 300 to 830 at 10 Hz.
11. **Firing rates separate the points.** The winner's attractor rate at 15% coherence goes from 24 to 36 Hz along the ridge. Its rate at the decision changes much less, from 20.2 to 22.2 Hz.
12. **The regression network recovers `jll` poorly because of the trade-off with `beta`.** With all four parameters free, R² is 0.28 for `jll` and 0.79 for `beta`. Fixing `beta` raises `jll` to 0.90; fixing `jll` raises `beta` to 0.95.
13. **The results do not depend on the integration step.**

## Time-step convergence

**Script and output:** `timestep_convergence.py`, `results/timestep_convergence.csv`.

**Design:** three parameter sets (the anchor and the iso-λ points at `jll` = 0.25 and 0.30), three coherences (0, 12.8% and 51.2%), steps of 1, 0.5, 0.25 and 0.1 ms, 40,000 trials per condition.

| Step (ms) | Largest accuracy difference | Largest difference in RT quantile 0.1 | 0.5 | 0.9 |
|---|---|---|---|---|
| 1 | 0.006 | 0.5% | 0.4% | 0.8% |
| 0.5 | 0.004 | 0.4% | 0.3% | 0.7% |
| 0.25 | 0.006 | 0.5% | 0.4% | 0.5% |

Differences are from the 0.1 ms step, over the nine conditions. They do not shrink with the step, so they reflect sampling error: the standard error of accuracy at zero coherence is 0.003.

## Iso-λ ridge

**Script and outputs:** `ridge_validation.py`, `results/ridge_validation_thr{15,10}.{csv,png}`.

**Design:** A, B and C lie on the iso-λ curve through the anchor, at `jll` = 0.25, 0.27 and 0.30 (`beta` = 1.0084, 0.9935 and 0.9751; λ = 1.24 to 1.26 per second). B+ and B− shift `beta` by ±0.01 from B. Six coherences, 5,000 trials per condition.

### Accuracy and RT at 15 Hz

| Coherence | Acc A | Acc B | Acc C | Acc B+ | Acc B− | RT A | RT B | RT C | RT B+ | RT B− |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.499 | 0.497 | 0.503 | 0.502 | 0.497 | 1595 | 1438 | 1314 | 919 | 2098 |
| 0.032 | 0.685 | 0.667 | 0.654 | 0.630 | 0.857 | 1517 | 1384 | 1237 | 882 | 2078 |
| 0.064 | 0.819 | 0.810 | 0.793 | 0.736 | 0.973 | 1421 | 1307 | 1168 | 852 | 2012 |
| 0.128 | 0.970 | 0.959 | 0.947 | 0.903 | 0.999 | 1230 | 1132 | 1040 | 770 | 1813 |
| 0.256 | 1.000 | 1.000 | 0.998 | 0.998 | 1.000 | 945 | 887 | 827 | 635 | 1345 |
| 0.512 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 663 | 638 | 612 | 483 | 887 |

RT in ms. B− does not decide on 79% of trials at zero coherence; A, B and C on 10%, 5% and 2%.

### Largest differences across coherences

| Pair | Accuracy, 15 Hz (SE) | RT, 15 Hz (SE) | Accuracy, 10 Hz (SE) | RT, 10 Hz (SE) |
|---|---|---|---|---|
| A, B | 0.018 (0.010) | 9.9% (1.0%) | 0.017 (0.010) | 7.2% (1.0%) |
| B, C | 0.018 (0.008) | 10.6% (0.8%) | 0.013 (0.010) | 9.1% (0.8%) |
| A, C | 0.031 (0.010) | 18.5% (0.6%) | 0.030 (0.010) | 13.5% (1.0%) |
| B, B+ | 0.074 (0.008) | 36.3% (0.7%) | 0.077 (0.008) | 39.2% (0.6%) |
| B, B− | 0.190 (0.012) | 60.2% (0.8%) | 0.183 (0.011) | 66.2% (0.8%) |

SE is the standard error of the difference at the coherence where it is largest.

### Firing rates at 15% coherence, 15 Hz

| Point | Noiseless winner attractor (Hz) | Simulated winner at decision (Hz) | Mean of both populations, first 100 ms (Hz) |
|---|---|---|---|
| A | 24.1 | 20.2 | 2.77 |
| B | 29.1 | 20.8 | 2.37 |
| C | 36.8 | 22.2 | 1.96 |
| B+ | 30.8 | 20.8 | 2.93 |
| B− | 27.3 | 20.5 | 1.97 |

At 10 Hz the winner's rate at decision is 14.4 to 15.5 Hz; the attractor rates do not depend on the threshold. Trials stop at the threshold (S = 0.49 at 15 Hz), before the attractor (S = 0.61 to 0.70) is reached.

## Calibrated ridge

**Script and outputs:** `corrected_ridge.py`, `results/corrected_ridge_thr15*`, `_thr10*` and `_thr15_dt025*`.

**Calibration:** for each `jll` in 0.25, 0.26, …, 0.30, `beta` is found by bisection so that the model matches the anchor at 6.4% coherence, where accuracy is 0.82. This is done on RT and, separately, on accuracy, with 20,000 trials and common random numbers, repeated over 3 seeds.

**Validation:** the RT-calibrated points are simulated with fresh seeds at six coherences, 10,000 trials each. The joint choice and RT distribution is compared with the anchor by a χ² test on 13 bins per coherence (6 correct-RT and 6 error-RT bins at the anchor's quantiles, plus non-decisions), pooled over coherences (60 degrees of freedom). A second, independent simulation of the anchor gives the null.

### Calibrated `beta`

| `jll` | Iso-λ | 15 Hz, RT | 15 Hz, accuracy | 10 Hz, RT | 10 Hz, accuracy |
|---|---|---|---|---|---|
| 0.25 | 1.00845 | 1.00968 | 1.00962 | 1.00899 | 1.00929 |
| 0.26 | 1.00067 | 1.00073 | 1.00068 | 1.00070 | 1.00087 |
| 0.27 | 0.99354 | 0.99272 | 0.99280 | 0.99310 | 0.99313 |
| 0.28 | 0.98695 | 0.98544 | 0.98585 | 0.98612 | 0.98591 |
| 0.29 | 0.98081 | 0.97875 | 0.97929 | 0.97962 | 0.97950 |
| 0.30 | 0.97507 | 0.97257 | 0.97310 | 0.97354 | 0.97341 |

Means over 3 seeds. The seed-to-seed SD is at most 0.0001 for the RT calibration and 0.0004 for the accuracy calibration.

- **The calibrated ridge is steeper than the iso-λ curve**: by +0.0012 at `jll` = 0.25 and −0.0025 at 0.30, at 15 Hz.
- **The RT and accuracy calibrations nearly coincide.** At 15 Hz they differ by at most 0.0005, at `jll` of 0.28 and above, where the accuracy calibration gives the larger `beta`. That is about twice the SD of the accuracy calibration, and the 0.25 ms run shows the same difference. At 10 Hz they differ by at most 0.0003.

### Validation with fresh seeds

| `jll` | 15 Hz: largest accuracy difference | 15 Hz: largest RT difference | 15 Hz: χ² | 15 Hz: trials for 80% power | 15 Hz, 0.25 ms step: χ² | 10 Hz: χ² | 10 Hz: trials for 80% power |
|---|---|---|---|---|---|---|---|
| Anchor again | 0.009 | 0.5% | 72 | – | 74 | 66 | – |
| 0.25 | 0.018 | 1.8% | 207 | 2,200 | 190 | 455 | 830 |
| 0.26 | 0.007 | 0.9% | 57 | – | 93 | 70 | 33,000 |
| 0.27 | 0.013 | 0.9% | 81 | 16,000 | 80 | 166 | 3,100 |
| 0.28 | 0.012 | 1.5% | 118 | 5,600 | 131 | 524 | 700 |
| 0.29 | 0.006 | 1.5% | 137 | 4,200 | 119 | 902 | 390 |
| 0.30 | 0.004 | 1.5% | 166 | 3,100 | 167 | 1140 | 300 |

χ² has 60 degrees of freedom, so 79 corresponds to p = 0.05. The power figure is trials per coherence in each of two samples, at α = 0.05, extrapolated from the excess of χ² over its degrees of freedom. It is a rough guide, and unreliable where χ² is close to 60.

### Where the mismatch is

RT difference from the anchor (%), by coherence:

| Coherence | 15 Hz, `jll` 0.25 | 15 Hz, `jll` 0.30 | 10 Hz, `jll` 0.25 | 10 Hz, `jll` 0.30 |
|---|---|---|---|---|
| 0 | +1.8 | −0.3 | +0.8 | +0.1 |
| 0.032 | −0.3 | −0.4 | −0.4 | −1.2 |
| 0.064 | +0.5 | +0.6 | +0.6 | +0.3 |
| 0.128 | +0.2 | +0.2 | −0.6 | +1.6 |
| 0.256 | −0.2 | +1.1 | −1.7 | +3.8 |
| 0.512 | −1.9 | +1.5 | −3.6 | +5.6 |

The independent simulations of the anchor differ from each other by at most 0.5% at 15 Hz and 0.7% at 10 Hz.

- **Up to 12.8% coherence the points match the anchor.** At 15 Hz the χ² per coherence is 8 to 26 for 12 degrees of freedom (p = 0.05 at 21), with the values above 20 at the two ends of the ridge.
- **The mismatch is at high coherence.** The 51.2% condition alone, with 5 degrees of freedom, contributes 119 of the total χ² of 207 at `jll` = 0.25, and 63 of 166 at 0.30. At 10 Hz it contributes 703 of 1140 at 0.30.
- **Accuracy carries no information there**: it is 1.000 at 25.6% and 51.2% coherence for every point.

## Theory against the simulated ridge

**Script and outputs:** `theory_ridge.py`, `results/theory_ridge.csv`, `theory_anchor.csv`, `theory_divergence.csv`, `theory_ridge.png`. The theory is described in [docs/model.md](../docs/model.md).

### Predicted ridge

Largest absolute error in `beta` over `jll` = 0.25 to 0.30, against the RT-calibrated ridge:

| Prediction | 15 Hz | 10 Hz |
|---|---|---|
| Iso-λ, noiseless model | 0.0025 | 0.0015 |
| Iso-λ, noise-averaged model | 0.0002 | 0.0012 |
| Reduced model, equal mean correct decision time at 6.4% coherence | 0.0004 | 0.0005 |

For scale, the ridge spans 0.037 in `beta`, and the seed-to-seed SD of the calibration is 0.0001 or less.

- **Iso-λ does not depend on the threshold, but the simulated ridge does**: it is shallower at 10 Hz. The reduced model reproduces the direction of this change and about a quarter of its size.
- **On the simulated ridge at 15 Hz the noise-averaged λ is nearly constant** (2.19 to 2.28 per second), while the gain falls from 92 to 62.

### Reduced model at the anchor

| Coherence | Accuracy, simulated | Predicted | Mean correct time at 15 Hz (ms), simulated | Predicted | At 10 Hz, simulated | Predicted |
|---|---|---|---|---|---|---|
| 0 | 0.500 | 0.500 | 1567 | 1652 | 1432 | 1459 |
| 0.032 | 0.673 | 0.647 | 1495 | 1562 | 1367 | 1374 |
| 0.064 | 0.818 | 0.774 | 1405 | 1467 | 1278 | 1282 |
| 0.128 | 0.962 | 0.934 | 1230 | 1270 | 1095 | 1093 |
| 0.256 | 1.000 | 0.999 | 930 | 957 | 807 | 795 |
| 0.512 | 1.000 | 1.000 | 655 | 674 | 555 | 534 |

Simulated values use 20,000 trials. Accuracy is shown at 15 Hz; at 10 Hz the simulated values differ by at most 0.006 and the predicted ones do not depend on the threshold.

### RT change along the ridge

RT relative to the anchor (%), each ridge matched to the anchor at 6.4% coherence:

| Coherence | 15 Hz, `jll` 0.25: simulated | Predicted | 15 Hz, `jll` 0.30: simulated | Predicted | 10 Hz, `jll` 0.25: simulated | Predicted | 10 Hz, `jll` 0.30: simulated | Predicted |
|---|---|---|---|---|---|---|---|---|
| 0 | +1.8 | +0.5 | −0.3 | −1.3 | +0.8 | +0.7 | +0.1 | −1.7 |
| 0.128 | +0.2 | −0.7 | +0.2 | +1.7 | −0.6 | −1.0 | +1.6 | +2.4 |
| 0.256 | −0.2 | −2.0 | +1.1 | +4.9 | −1.7 | −2.9 | +3.8 | +6.9 |
| 0.512 | −1.9 | −3.2 | +1.5 | +8.4 | −3.6 | −4.6 | +5.6 | +11.8 |

Simulated values are median correct RTs, with a sampling error of about 0.5%; predicted values are mean correct decision times of the reduced model.

- **Sign and trend are predicted**: RT at high coherence falls below the anchor's for `jll` below the anchor and rises above it for `jll` above, more so at 10 Hz.
- **The size is overestimated**, by a factor of 1.3 to 2 at 10 Hz and up to 5.5 at 15 Hz, at 51.2% coherence. The reduced model is linear and ignores the relaxation from the resting state, and it is less accurate for the higher threshold, which lies further from the symmetric state.

## Parameter recovery with the network

**Script and outputs:** `recovery_scaling.py`, `results/recovery/`.

**Design:** the design of the thesis: 5,000 parameter sets from the priors, 10,000 trials each at 15% coherence, 13 summary features, a 128-128-256 network trained for 50 epochs (RMSprop, learning rate 4.97e-4, momentum 0.796, batch 50), and an 80/20 split. R² is the squared Pearson correlation on the test split, averaged over three training seeds; ranges are over seeds.

### All four parameters free

| Threshold | Scaling | `jll` | `jlr` | `ndt` | `beta` |
|---|---|---|---|---|---|
| 15 Hz | None (thesis) | 0.10 (0.08–0.11) | 0.60 | 0.92 | 0.64 (0.56–0.71) |
| 15 Hz | Targets z-scored | 0.13 (0.11–0.16) | 0.68 | 0.93 | 0.73 |
| 15 Hz | Inputs and targets z-scored | 0.28 (0.23–0.31) | 0.78 | 0.94 | 0.79 (0.76–0.81) |
| 10 Hz | Inputs and targets z-scored | 0.18 (0.16–0.19) | 0.78 | 0.92 | 0.75 |

### One parameter fixed (15 Hz, inputs and targets z-scored)

| Dataset | `jll` | `jlr` | `ndt` | `beta` |
|---|---|---|---|---|
| All free | 0.28 | 0.78 | 0.94 | 0.79 |
| `beta` fixed at 1 | 0.90 | 0.77 | 0.97 | – |
| `jll` fixed at 0.2609 | – | 0.80 | 0.95 | 0.95 |

- **The published pattern is reproduced without scaling**: 0.10 for `jll` and 0.64 for `beta`, against 0.11 and 0.69 in the thesis.
- **Scaling helps but does not remove the problem.** `jll` rises from 0.10 to 0.28.
- **The trade-off between `jll` and `beta` is the main limit.** Fixing either one makes the other recoverable.

### Composition of the datasets

Of the 5,000 parameter sets at 15 Hz, 2,620 (52%) pass the training filter. The filter drops sets with accuracy of 0.999 or more (20%) and sets with 20% or more non-decisions (44%); 28% of all sets never decide. For 8% of sets the resting state is at or above the threshold, so they yield only non-decisions (10% at 10 Hz).

**Limitation:** one network with a fixed training budget measures what this network learns, not the information in the data. Posterior estimation is needed for the identifiability claim itself.

## Posterior estimation and experimental design

**Scripts and outputs:** `design_bank.py` and `posterior_design.py`; `results/design/posterior_design.csv`, `results/design/posterior_anchor.npz`, `results/posterior_design.png`.

**Simulation bank:** 50,000 parameter sets from the priors, each simulated at six coherences with 2,000 trials, under thresholds of 15 and 10 Hz. Summary features are stored for the first 125, 250, 500, 1,000 and 2,000 trials. Sets with 20% or more non-decisions at zero coherence are excluded, which leaves 22,103 sets valid at both thresholds. The prior is therefore restricted to parameter sets that perform the task.

**Inference:** for each design, a neural posterior estimator (`sbi`, neural spline flow) is trained on the 14 summary features of each condition of the design, for all four parameters. 1,000 parameter sets are held out for testing. Each number below is the median over those test sets.

### Posterior SD of `jll`, relative to its prior SD

| Thresholds | Coherences (%) | 125 trials | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| 15 Hz | 12.8 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 |
| 15 Hz | 3.2, 12.8 | 0.97 | 0.98 | 0.98 | 0.97 | 0.99 |
| 15 Hz | 12.8, 51.2 | 0.98 | 0.96 | 0.96 | 0.98 | 0.98 |
| 15 Hz | 25.6, 51.2 | 0.98 | 0.99 | 0.97 | 0.98 | 1.00 |
| 15 Hz | 0, 3.2, 6.4, 12.8 | 0.98 | 0.97 | 0.98 | 0.97 | 0.96 |
| 15 Hz | All six | 0.98 | 0.97 | 0.96 | 0.90 | 0.95 |
| 15 and 10 Hz | 12.8 | 0.83 | 0.78 | 0.69 | 0.59 | 0.46 |
| 15 and 10 Hz | All six | 0.61 | 0.49 | 0.44 | 0.37 | 0.30 |

Trials are per coherence and per threshold.

### The same with `jlr` and `ndt` known

| Thresholds | Coherences (%) | 125 trials | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| 15 Hz | 12.8 | 0.93 | 0.88 | 0.79 | 0.74 | 0.64 |
| 15 Hz | 3.2, 12.8 | 0.87 | 0.81 | 0.69 | 0.62 | 0.54 |
| 15 Hz | 12.8, 51.2 | 0.84 | 0.77 | 0.71 | 0.58 | 0.49 |
| 15 Hz | 25.6, 51.2 | 0.91 | 0.85 | 0.78 | 0.69 | 0.67 |
| 15 Hz | 0, 3.2, 6.4, 12.8 | 0.83 | 0.75 | 0.61 | 0.50 | 0.44 |
| 15 Hz | All six | 0.70 | 0.60 | 0.48 | 0.40 | 0.34 |
| 15 and 10 Hz | 12.8 | 0.80 | 0.73 | 0.64 | 0.52 | 0.41 |
| 15 and 10 Hz | All six | 0.46 | 0.37 | 0.31 | 0.23 | 0.19 |

This is the conditional posterior of `jll` and `beta` with the other two parameters at their true values, evaluated on a grid for 200 test sets.

- **At about 2,000 trials in total**, the single-threshold designs give 0.58 to 0.69: one coherence 0.64, 3.2% and 12.8% 0.62, 12.8% and 51.2% 0.58, the four low coherences 0.61, and the two high coherences alone 0.69.
- **High coherences alone are the worst choice**, and they stop improving beyond 1,000 trials.

### Other parameters, single threshold

| Parameter | Posterior SD / prior SD, one coherence (12.8%) at 125 to 2,000 trials | All six coherences |
|---|---|---|
| `beta` | 0.64 to 0.54 | 0.58 to 0.51 |
| `beta`, with `jlr` and `ndt` known | 0.52 to 0.36 | 0.39 to 0.19 |
| `jlr` | 0.77 to 0.54 | 0.69 to 0.45 |
| `ndt` | 0.40 to 0.21 | 0.16 to 0.20 |

With both thresholds and all six coherences, `beta` reaches 0.31, `jlr` 0.26 and `ndt` 0.15 at 2,000 trials.

### Recovery by the posterior mean

R² between posterior mean and true value, at 2,000 trials per condition:

| Design | `jll` | `beta` |
|---|---|---|
| One coherence, 15 Hz | 0.13 | 0.74 |
| All six coherences, 15 Hz | 0.15 | 0.76 |
| One coherence, 15 and 10 Hz | 0.78 | 0.89 |
| All six coherences, 15 and 10 Hz | 0.93 | 0.95 |

### Posterior at the anchor

A synthetic experiment at the anchor (`jll` 0.2609, `jlr` 0.0497, `ndt` 300 ms, `beta` 1), with 2,000 trials per condition:

| Design | `jll` mean ± SD | `beta` mean ± SD | Correlation |
|---|---|---|---|
| 12.8%, 15 Hz | 0.272 ± 0.015 | 0.999 ± 0.010 | −0.88 |
| All six, 15 Hz | 0.273 ± 0.014 | 0.990 ± 0.010 | −0.97 |
| All six, 15 and 10 Hz | 0.258 ± 0.003 | 1.003 ± 0.005 | −0.79 |

The prior SD of `jll` is 0.014. With one threshold the posterior runs along the calibrated ridge across the whole prior range of `jll` (panel d of the figure).

### Checks

- **Calibration.** Over the 40 designs, central 50% intervals cover the true value in 46% to 55% of test sets and central 90% intervals in 89% to 93%, for every parameter. With 1,000 test sets the sampling error of these figures is 1.6 and 0.9 points.
- **Posterior predictive check.** For the anchor with all six coherences, all 76 observed features lie inside the 95% interval of data simulated from 200 posterior samples.

## Limitations

- **One summary statistic at one coherence defines the calibrated ridge.** The agreement of the RT and accuracy calibrations and the validation across coherences check how far it generalises.
- **The power figures are extrapolations** from a single χ² value per point.
- **The recovery experiment uses a single coherence (15%)**, at which accuracy is at ceiling for a fifth of the prior.
- **Modelling choices not varied here**: the starting state (resting state, no trial-to-trial variability), the threshold on the gating variable, and the noise amplitude.
- **The two-threshold design is idealised.** Both thresholds are assumed known and every other parameter is shared between conditions. A real speed–accuracy manipulation has unknown thresholds, which would have to be inferred.
- **Posteriors use 14 summary features per condition.** Features that use more of the RT distributions could identify more.
- **Each design was fitted once.** Values from repeated fits would differ by a few hundredths: the `jll` width for all six coherences is 0.90 at 1,000 trials and 0.95 at 2,000.
- **The conditional posteriors are slices of an estimated four-dimensional density**, which is less reliable than its marginals.

## What changed from the earlier results

The earlier version of these notes used the numerics of the thesis code: single precision, a noise update with a stationary SD of 0.0163 nA instead of 0.0141, starting values drawn from 0 to 0.1, and the C library's random numbers.

- **Same conclusions:** iso-λ points differ in behaviour; a tilted ridge matches mean behaviour closely; RT distributions and firing rates separate the points; fixing `jll` or `beta` makes the other recoverable.
- **Scaling explains less.** With the thesis numerics, z-scoring raised the R² of `jll` from 0.18 to 0.67, which suggested that the poor recovery in the thesis was mostly a training artefact. With the present simulator it rises from 0.10 to 0.28, and the trade-off with `beta` is the main limit.
- **Accuracy is higher**: 0.96 at 12.8% coherence at the anchor, against 0.90 before, because the noise is weaker and trials no longer start from random states.
- **Thesis configuration.** With the thesis numerics, four candidate settings (threshold 10 or 15 Hz, `I0` 0.3255 or 0.329) all gave R² of 0.14 to 0.21 for `jll` and 0.72 to 0.79 for `beta` without scaling. The published values therefore could not identify the settings behind the thesis data.
