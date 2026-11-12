# Experiment notes

Results of 2026-11-11, generated with version 0.3.0 of the simulator. Earlier results, obtained with the numerics of the thesis code, are superseded; the last section says what changed.

Settings unless stated: `I0` = 0.3255 nA, `jlr` = 0.0497, `ndt` = 0, 1 ms step, threshold 15 Hz. The anchor is the reference point (`jll`, `beta`) = (0.2609, 1.0). RT is the median correct reaction time, and accuracy is computed over decided trials.

## Summary

1. **Points on the theoretical iso-λ ridge do not behave alike.** Between its ends, accuracy differs by up to 3.1 points and RT by up to 18% (14% at 10 Hz). A shift of 0.01 in `beta` off the ridge changes RT by 36% or more.
2. **A slightly tilted ridge matches behaviour at low and moderate coherence.** With `beta` calibrated on RT at 6.4% coherence, points with `jll` from 0.25 to 0.30 match the anchor at coherences up to 12.8%: the choice and RT distributions are statistically indistinguishable with 10,000 trials per coherence.
3. **High coherence breaks the degeneracy.** At 51.2% coherence, RT on the calibrated ridge differs from the anchor by up to 1.9% at 15 Hz and 5.6% at 10 Hz, in opposite directions at the two ends. Detecting it needs about 2,200 to 5,600 trials per coherence at 15 Hz and 300 to 830 at 10 Hz.
4. **Firing rates separate the points.** The winner's attractor rate at 15% coherence goes from 24 to 36 Hz along the ridge. Its rate at the decision changes much less, from 20.2 to 22.2 Hz.
5. **The network recovers `jll` poorly because of the trade-off with `beta`.** With all four parameters free, R² is 0.28 for `jll` and 0.79 for `beta`. Fixing `beta` raises `jll` to 0.90; fixing `jll` raises `beta` to 0.95. Without scaling of inputs and targets, as in the thesis, the values are 0.10 and 0.64.
6. **The results do not depend on the integration step.** A 0.25 ms step reproduces the calibrated ridge and its validation.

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

## Limitations

- **One summary statistic at one coherence defines the calibrated ridge.** The agreement of the RT and accuracy calibrations and the validation across coherences check how far it generalises.
- **The power figures are extrapolations** from a single χ² value per point.
- **The recovery experiment uses a single coherence (15%)**, at which accuracy is at ceiling for a fifth of the prior.
- **Modelling choices not varied here**: the starting state (resting state, no trial-to-trial variability), the threshold on the gating variable, and the noise amplitude.

## What changed from the earlier results

The earlier version of these notes used the numerics of the thesis code: single precision, a noise update with a stationary SD of 0.0163 nA instead of 0.0141, starting values drawn from 0 to 0.1, and the C library's random numbers.

- **Same conclusions:** iso-λ points differ in behaviour; a tilted ridge matches mean behaviour closely; RT distributions and firing rates separate the points; fixing `jll` or `beta` makes the other recoverable.
- **Scaling explains less.** With the thesis numerics, z-scoring raised the R² of `jll` from 0.18 to 0.67, which suggested that the poor recovery in the thesis was mostly a training artefact. With the present simulator it rises from 0.10 to 0.28, and the trade-off with `beta` is the main limit.
- **Accuracy is higher**: 0.96 at 12.8% coherence at the anchor, against 0.90 before, because the noise is weaker and trials no longer start from random states.
- **Thesis configuration.** With the thesis numerics, four candidate settings (threshold 10 or 15 Hz, `I0` 0.3255 or 0.329) all gave R² of 0.14 to 0.21 for `jll` and 0.72 to 0.79 for `beta` without scaling. The published values therefore could not identify the settings behind the thesis data.
