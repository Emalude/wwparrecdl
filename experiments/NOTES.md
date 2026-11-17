# Experiment notes

Results of 2026-11-11 to 2026-11-17, generated with version 0.3.0 of the simulator. Earlier results, obtained with the numerics of the thesis code, are superseded; the last section says what changed.

Settings unless stated: `I0` = 0.3255 nA, `jlr` = 0.0497, `ndt` = 0, 1 ms step, threshold 15 Hz. The anchor is the reference point (`jll`, `beta`) = (0.2609, 1.0). RT is the median correct reaction time, and accuracy is computed over decided trials.

## Summary

**What the data can identify**

1. **With a single threshold, no design tested identifies `jll`.** Across six coherence sets and 125 to 2,000 trials per coherence (up to 12,000 trials), the posterior of `jll` stays at 0.91 to 1.00 of its prior width. `beta` narrows to 0.53 to 0.69 of its prior, and the two are strongly correlated in the posterior (down to −0.94).
2. **Part of the freedom is absorbed by `jlr` and `ndt`.** If those two are known, six coherences with 2,000 trials each narrow `jll` to 0.24 of its prior width, against 0.51 for one coherence. More coherences and more trials both help; high coherences alone help least.
3. **A second threshold breaks the degeneracy only if both thresholds are known.** With trials at 15 and 10 Hz and the thresholds known, `jll` narrows to 0.26 with six coherences and 2,000 trials per condition, and 250 trials at one coherence under each threshold (500 trials) already give 0.67.
4. **With unknown thresholds, a speed–accuracy manipulation does not identify `jll`.** When each condition's threshold has to be inferred, `jll` stays at 0.81 to 0.91 of its prior width, and the thresholds themselves are hardly identified. Even threshold differences of 6 Hz or more leave it at 0.73.
5. **Firing rates identify `jll`.** Adding four trial-averaged rates per coherence, measured as spike counts, narrows `jll` from 0.93 of its prior width to 0.17 with one neuron recorded per population and 0.08 with ten (six coherences, 2,000 trials). One coherence, 125 trials and ten neurons already give 0.45.
6. **An unknown gain between model and recorded rates costs nothing, if early rates and rates at the decision are both measured** (0.07 with ten neurons and enough training). Either kind alone fails with an unknown gain; their ratios are what matters. **An unknown offset as well costs more** (`jll` at 0.30), but still leaves a large gain over behaviour alone.
7. **With rates, the threshold need not be known**: the rate at the decision pins it, and `jll` narrows to 0.10. With both gain and threshold unknown, `jll` narrows to 0.27.
8. **These posteriors are calibrated, and the negative results do not depend on the estimator's training budget.** Central 50% and 90% intervals cover the true value at close to the nominal rates in every study, and the widths in points 1 and 4 do not shrink with more simulations. The widths with firing rates were re-estimated with larger training sets and have largely converged.

**Real data**

9. **In the behaviour of two monkeys (Roitman & Shadlen, 2002), `jll` is not identified either.** The simulated data sets closest to each monkey's span the whole prior range of `jll`, with `jll` and `beta` negatively correlated (-0.55 to -0.86), under every variant of the model tried.
10. **The model fits one monkey adequately and the other only partly.** With the thesis settings it is too slow for both. A lower threshold fixes this for monkey 1; monkey 2's fast responses are not reproduced.
11. **The posterior estimator is unreliable on these data**, because the model cannot produce them exactly. Conclusions from real data rest on the closest-set analysis.
12. **The same holds in eight further sessions from two more monkeys** (Steinemann et al., 2024): the sets that fit each session's behaviour span the prior range of `jll` (IQR ratio 0.97 to 1.15). The fits again need low thresholds and almost no non-decision time.
13. **Whether LIP firing rates identify `jll` in real data remains untested.** Adding the recorded rates narrows `jll` among the closest sets, but the model does not reproduce those rates, the narrowing costs the fit to behaviour, and the comparison has little power even on synthetic data. A posterior estimator has the power on simulated sessions of this size (0.51 to 0.63 of the prior range, against 0.85 to 0.87 from behaviour), but on the recorded sessions its seeds disagree and its predictions miss the data.

**Why**

14. **Noise explains the tilt of the ridge.** The iso-λ curve of the noise-averaged model predicts the simulated ridge at 15 Hz to within 0.0002 in `beta`; the noiseless curve is off by up to 0.0025.
15. **A two-number reduced model predicts the ridge at both thresholds** to within 0.0005, and predicts accuracy within 0.05 and mean decision time within 6% at the anchor.
16. **It also explains why high coherence helps a little.** The model's gain changes by a third along the ridge, and low- and high-coherence decisions depend on it differently. The predicted RT differences have the right sign and coherence-dependence, but are 1.3 to 5.5 times too large at 51.2% coherence.

17. **It accounts for what each design identifies.** Each condition yields two numbers (a growth rate and a gain) plus the non-decision time. Counting these against the unknowns gives one undetermined direction with a single known threshold, none with two known thresholds, and two with two unknown thresholds, as observed.

**Direct tests of the ridge**

18. **Points on the noiseless iso-λ ridge do not behave alike.** Between its ends, accuracy differs by up to 3.1 points and RT by up to 18% (14% at 10 Hz). A shift of 0.01 in `beta` off the ridge changes RT by 36% or more.
19. **A ridge calibrated on behaviour is degenerate up to 12.8% coherence** (with `jlr` and `ndt` fixed): choice and RT distributions are statistically indistinguishable with 10,000 trials per coherence.
20. **High coherence separates the points.** At 51.2% coherence, RT on the calibrated ridge differs from the anchor by up to 1.9% at 15 Hz and 5.6% at 10 Hz. Detecting it needs about 2,200 to 5,600 trials per coherence at 15 Hz and 300 to 830 at 10 Hz.
21. **Firing rates separate the points.** The winner's attractor rate at 15% coherence goes from 24 to 36 Hz along the ridge. Its rate at the decision changes much less, from 20.2 to 22.2 Hz.
22. **The regression network recovers `jll` poorly because of the trade-off with `beta`.** With all four parameters free, R² is 0.28 for `jll` and 0.79 for `beta`. Fixing `beta` raises `jll` to 0.90; fixing `jll` raises `beta` to 0.95.
23. **The results do not depend on the integration step.**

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

**Inference:** for each design, a neural posterior estimator (`wwparrecdl.inference`, a neural spline flow trained with `sbi`) is trained on the 14 summary features of each condition of the design, for all four parameters. 1,000 parameter sets are held out for testing.

**Width measure:** the interquartile range (IQR) of the posterior relative to the prior's, as the median over the test sets. A value of 1 means the data say nothing about the parameter. The IQR is used because the SD is inflated by the tails of the estimated density.

### Posterior width of `jll`

| Thresholds | Coherences (%) | 125 trials | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| 15 Hz | 12.8 | 0.95 | 0.96 | 0.95 | 0.96 | 0.97 |
| 15 Hz | 3.2, 12.8 | 0.93 | 0.96 | 0.94 | 0.96 | 0.96 |
| 15 Hz | 12.8, 51.2 | 0.95 | 0.96 | 0.95 | 0.94 | 0.98 |
| 15 Hz | 25.6, 51.2 | 0.95 | 0.98 | 0.97 | 0.95 | 1.00 |
| 15 Hz | 0, 3.2, 6.4, 12.8 | 0.97 | 0.96 | 0.96 | 0.93 | 0.97 |
| 15 Hz | All six | 0.94 | 0.94 | 0.92 | 0.91 | 0.92 |
| 15 and 10 Hz | 12.8 | 0.75 | 0.67 | 0.56 | 0.49 | 0.38 |
| 15 and 10 Hz | All six | 0.53 | 0.41 | 0.34 | 0.29 | 0.26 |

Trials are per coherence and per threshold. The two thresholds are assumed known.

### The same with `jlr` and `ndt` known

| Thresholds | Coherences (%) | 125 trials | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| 15 Hz | 12.8 | 0.87 | 0.83 | 0.72 | 0.61 | 0.51 |
| 15 Hz | 3.2, 12.8 | 0.78 | 0.71 | 0.59 | 0.48 | 0.38 |
| 15 Hz | 12.8, 51.2 | 0.79 | 0.66 | 0.58 | 0.49 | 0.39 |
| 15 Hz | 25.6, 51.2 | 0.87 | 0.80 | 0.66 | 0.61 | 0.55 |
| 15 Hz | 0, 3.2, 6.4, 12.8 | 0.71 | 0.61 | 0.51 | 0.42 | 0.31 |
| 15 Hz | All six | 0.62 | 0.47 | 0.39 | 0.32 | 0.24 |
| 15 and 10 Hz | 12.8 | 0.74 | 0.62 | 0.51 | 0.45 | 0.34 |
| 15 and 10 Hz | All six | 0.41 | 0.31 | 0.25 | 0.19 | 0.18 |

This is the conditional posterior of `jll` and `beta` with the other two parameters at their true values, evaluated on a grid for 200 test sets.

- **At about 2,000 trials in total**, the single-threshold designs give 0.48 to 0.61: one coherence 0.51, 3.2% and 12.8% 0.48, 12.8% and 51.2% 0.49, the four low coherences 0.51, and the two high coherences alone 0.61.
- **High coherences alone are among the weakest choices**; coherences where accuracy is below ceiling carry most of the information.

### Other parameters, single threshold

| Parameter | One coherence (12.8%), 125 to 2,000 trials | All six coherences |
|---|---|---|
| `beta` | 0.60 to 0.55 | 0.57 to 0.53 |
| `beta`, with `jlr` and `ndt` known | 0.55 to 0.33 | 0.39 to 0.16 |
| `jlr` | 0.74 to 0.43 | 0.64 to 0.33 |
| `ndt` | 0.29 to 0.13 | 0.11 to 0.07 |

With both thresholds known and all six coherences, `beta` reaches 0.24, `jlr` 0.13 and `ndt` 0.04 at 2,000 trials.

### Recovery by the posterior mean

R² between posterior mean and true value, at 2,000 trials per condition:

| Design | `jll` | `beta` |
|---|---|---|
| One coherence, 15 Hz | 0.13 | 0.74 |
| All six coherences, 15 Hz | 0.16 | 0.76 |
| One coherence, 15 and 10 Hz known | 0.77 | 0.89 |
| All six coherences, 15 and 10 Hz known | 0.91 | 0.94 |

### Posterior at the anchor

A synthetic experiment at the anchor (`jll` 0.2609, `jlr` 0.0497, `ndt` 300 ms, `beta` 1), with 2,000 trials per condition:

| Design | `jll` median (quartiles) | `beta` median (quartiles) | Correlation |
|---|---|---|---|
| 12.8%, 15 Hz | 0.271 (0.259 to 0.286) | 1.000 (0.992 to 1.007) | -0.88 |
| All six, 15 Hz | 0.272 (0.261 to 0.284) | 0.991 (0.982 to 0.999) | -0.96 |
| All six, 15 and 10 Hz known | 0.258 (0.256 to 0.260) | 1.003 (1.000 to 1.005) | -0.74 |

The quartiles of the prior of `jll` are 0.265 and 0.289. With one threshold the posterior runs along the calibrated ridge across the whole prior range of `jll` (panel d of the figure).

### Checks

- **Calibration.** Over the 40 designs, central 50% intervals cover the true value in 47% to 57% of test sets and central 90% intervals in 88% to 94%, for every parameter. With 1,000 test sets the sampling error of these figures is 1.6 and 0.9 points.
- **Posterior predictive check.** For the anchor with all six coherences, 75 of the 76 observed features lie inside the 95% interval of data simulated from 200 posterior samples.
- **Repeatability.** Two complete runs whose inputs differed only in floating-point rounding gave width estimates that differ with an SD of 0.015; 95% of the differences are below 0.033.

## Speed–accuracy manipulation with unknown thresholds

**Script and outputs:** `threshold_design.py`; `results/design/threshold_design.csv`, `threshold_separation.csv`, `results/threshold_design.png`.

**Design:** a second bank of 50,000 parameter sets, each with two thresholds drawn independently from 8 to 20 Hz and ordered into a speed condition (the lower) and an accuracy condition. Every other parameter is shared between the conditions. 22,478 sets are valid in both. Posteriors are estimated for the accuracy condition alone or for both, with the thresholds either given to the estimator as data (known) or inferred (free).

### Posterior width of `jll`

| Coherences (%) | Scenario | 125 trials | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| 12.8 | One condition, threshold known | 0.95 | 0.96 | 0.96 | 0.96 | 0.92 |
| 12.8 | One condition, threshold free | 0.97 | 0.94 | 0.94 | 0.94 | 0.95 |
| 12.8 | Two conditions, thresholds known | 0.82 | 0.77 | 0.73 | 0.57 | 0.67 |
| 12.8 | Two conditions, thresholds free | 0.91 | 0.89 | 0.87 | 0.86 | 0.88 |
| All six | One condition, threshold known | 0.92 | 0.81 | 0.88 | 0.87 | 0.95 |
| All six | One condition, threshold free | 0.88 | 0.84 | 0.86 | 0.92 | 0.92 |
| All six | Two conditions, thresholds known | 0.62 | 0.47 | 0.52 | 0.49 | 0.55 |
| All six | Two conditions, thresholds free | 0.83 | 0.84 | 0.83 | 0.81 | 0.82 |

The rows with known thresholds are upper bounds: that estimator has not converged (see the check below).

### Posterior width of the thresholds, when free

| Coherences (%) | Threshold, scenario | 125 trials | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| 12.8 | Accuracy, one condition | 0.96 | 0.98 | 0.95 | 0.95 | 0.97 |
| 12.8 | Accuracy, two conditions | 0.93 | 0.96 | 1.00 | 0.95 | 0.97 |
| All six | Accuracy, one condition | 0.95 | 0.93 | 0.93 | 0.96 | 0.98 |
| All six | Accuracy, two conditions | 0.95 | 0.94 | 0.92 | 0.88 | 0.95 |
| 12.8 | Speed, two conditions | 0.80 | 0.80 | 0.78 | 0.74 | 0.74 |
| All six | Speed, two conditions | 0.71 | 0.73 | 0.69 | 0.68 | 0.71 |

- **With the thresholds free, a second condition barely helps**: `jll` stays at 0.81 to 0.91 of its prior width, against 0.81 to 0.97 with one condition.
- **The thresholds themselves are not identified.** The accuracy threshold stays at 0.88 to 1.00 of its prior width. The speed threshold reaches 0.68 to 0.80, part of which comes from knowing that it is the lower of the two.
- **Even large threshold differences help little.** With six coherences and free thresholds, by the difference between the two thresholds:

| Trials | Under 1 Hz | 1 to 2 | 2 to 4 | 4 to 6 | 6 to 12 Hz |
|---|---|---|---|---|---|
| 250 | 0.87 | 0.86 | 0.87 | 0.85 | 0.75 |
| 1,000 | 0.86 | 0.85 | 0.84 | 0.80 | 0.73 |
| 2,000 | 0.86 | 0.85 | 0.84 | 0.81 | 0.73 |

- **Calibration.** Coverage of 50% intervals is 47% to 57% and of 90% intervals 88% to 94%, over all parameters and fits.

### Are the estimators the limit?

**Script and output:** `estimator_checks.py`, `results/design/estimator_checks.csv`. A calibrated estimator can still be wider than the true posterior. For six coherences and 2,000 trials, each estimator was retrained with fewer simulations and, with all of them, under three seeds:

| Design | `jll` width, 5,000 simulations | 10,000 | About 21,000 (three seeds) | Log posterior at the true value, 5,000 | 10,000 | About 21,000 |
|---|---|---|---|---|---|---|
| One condition, threshold known (15 Hz) | 0.94 | 0.94 | 0.96, 0.94, 0.90 | 8.5 | 9.2 | 9.7, 10.0, 9.7 |
| Two conditions, thresholds free | 0.78 | 0.82 | 0.87, 0.84, 0.86 | 5.6 | 7.7 | 7.8, 7.8, 8.2 |
| Two conditions, thresholds known (random) | 0.79 | 0.69 | 0.32, 0.40, 0.55 | 8.4 | 10.0 | 11.4, 10.8, 10.6 |

- **The two negative results are stable**: with one known threshold, and with two free thresholds, the width of `jll` does not shrink with more simulations and varies little between seeds.
- **The estimator for two known, random thresholds has not converged**: its width still falls steeply with the number of simulations and differs widely between seeds. Its rows in the tables above are therefore upper bounds. The study with thresholds fixed at 15 and 10 Hz, which poses an easier estimation problem, is the reliable figure for known thresholds (0.26 at 2,000 trials and six coherences).

### Interpretation with the reduced model

In the reduced model each condition is described by two numbers, the growth rate λ and the gain k = g/θ_u, plus the non-decision time. λ and g depend on `jll`, `jlr` and `beta`; the threshold enters only through θ_u. Counting unknowns against these numbers matches every result above:

| Design | Unknowns | Numbers the data determine | Left undetermined |
|---|---|---|---|
| One condition, threshold known | `jll`, `jlr`, `beta`, `ndt` | λ, k, `ndt` | One direction: the ridge |
| One condition, `jlr` and `ndt` also known | `jll`, `beta` | λ, k | None |
| Two conditions, thresholds known | `jll`, `jlr`, `beta`, `ndt` | λ, k₁, k₂, `ndt` | None |
| Two conditions, thresholds free | the same and two thresholds | λ, k₁, k₂, `ndt` | Two directions |

Coherence is a known input that scales the stimulus term, so in the reduced model it adds no number; the small gain from high coherence comes from effects outside it. This counting is an interpretation: it was not tested separately.

## Firing rates

**Script and outputs:** `neural_design.py`; `results/design/neural_design.csv`, `neural_anchor.npz`, `results/neural_design.png`.

**Neural data:** four trial-averaged firing rates per coherence are added to the behavioural features: the rate of each population over the first 100 ms after stimulus onset ("early"), and the rates of the winning and losing populations at the decision.

**Measurement:** each rate is measured from spike counts. Every recorded neuron fires as a Poisson process at the rate of its population, and spikes are counted in a 100 ms window (early rates) or a 50 ms window (rates at the decision) in every trial. The noise therefore depends on the number of trials and on the number of neurons recorded per population (1, 10 or 100).

**Unknown gain:** to test whether absolute rates are needed, each data set's rates are multiplied by a factor drawn between 0.5 and 2 (uniform in its logarithm) that the estimator is not told.

**Banks:** two new banks of 50,000 parameter sets with firing rates, one with the threshold at 15 Hz (22,478 valid sets) and one with a threshold drawn from 8 to 20 Hz for each set (22,512 valid sets), at 125, 500 and 2,000 trials per coherence. Inference and width measure are as in the previous sections.

### Posterior width of `jll`, threshold known

| Coherences (%) | Data | Neurons per population | 125 trials | 500 | 2,000 |
|---|---|---|---|---|---|
| 12.8 | Behaviour only | – | 0.96 | 0.97 | 0.96 |
| 12.8 | Behaviour and rates, gain known | 1 | 0.71 | 0.52 | 0.35 |
| 12.8 | Behaviour and rates, gain known | 10 | 0.45 | 0.26 | 0.17 |
| 12.8 | Behaviour and rates, gain known | 100 | 0.28 | 0.16 | 0.13 |
| 12.8 | Behaviour and rates, gain unknown | 1 | 0.70 | 0.51 | 0.35 |
| 12.8 | Behaviour and rates, gain unknown | 10 | 0.46 | 0.29 | 0.17 |
| 12.8 | Behaviour and rates, gain unknown | 100 | 0.32 | 0.18 | 0.13 |
| All six | Behaviour only | – | 0.96 | 0.87 | 0.93 |
| All six | Behaviour and rates, gain known | 1 | 0.44 | 0.27 | 0.17 |
| All six | Behaviour and rates, gain known | 10 | 0.21 | 0.14 | 0.08 |
| All six | Behaviour and rates, gain known | 100 | 0.12 | 0.09 | 0.07 |
| All six | Behaviour and rates, gain unknown | 1 | 0.46 | 0.32 | 0.23 |
| All six | Behaviour and rates, gain unknown | 10 | 0.22 | 0.19 | 0.24 |
| All six | Behaviour and rates, gain unknown | 100 | 0.17 | 0.12 | 0.10 |

- **Firing rates identify `jll`.** With six coherences and 2,000 trials, the width falls from 0.93 with behaviour alone to 0.17 with one neuron per population and 0.08 with ten.
- **Little data is needed.** One coherence, 125 trials and ten neurons give 0.45, less than any behavioural design with a single threshold.
- **An unknown gain does not undo the benefit.** With ten neurons and six coherences the width is 0.19 to 0.24, against 0.08 to 0.21 with the gain known.

### Which rates matter

Ten neurons per population, threshold known:

| Coherences (%) | Rates used | Gain known: 125 trials | 500 | 2,000 | Gain unknown: 125 trials | 500 | 2,000 |
|---|---|---|---|---|---|---|---|
| 12.8 | Early rates only | 0.66 | 0.54 | 0.44 | 0.89 | 0.89 | 0.87 |
| 12.8 | Rates at decision only | 0.62 | 0.42 | 0.23 | 0.88 | 0.79 | 0.65 |
| 12.8 | Both | 0.45 | 0.26 | 0.17 | 0.46 | 0.29 | 0.17 |
| All six | Early rates only | 0.58 | 0.49 | 0.36 | 0.87 | 0.87 | 0.84 |
| All six | Rates at decision only | 0.35 | 0.19 | 0.12 | 0.81 | 0.76 | 0.56 |
| All six | Both | 0.21 | 0.14 | 0.08 | 0.22 | 0.19 | 0.24 |

- **With a known gain, the rates at the decision carry most of the information**, and the early rates add to it.
- **With an unknown gain, neither kind of rate is enough alone**: early rates leave `jll` at 0.84 and rates at the decision at 0.56 (six coherences, 2,000 trials). Together they give 0.24, because their ratios do not depend on the gain.

### Threshold unknown

Ten neurons per population; the threshold is inferred with the other parameters.

Posterior width of `jll`:

| Coherences (%) | Data | 125 trials | 500 | 2,000 |
|---|---|---|---|---|
| 12.8 | Behaviour only | 0.96 | 0.99 | 0.95 |
| 12.8 | Behaviour and rates, gain known | 0.46 | 0.30 | 0.36 |
| 12.8 | Behaviour and rates, gain unknown | 0.68 | 0.60 | 0.59 |
| All six | Behaviour only | 0.94 | 0.87 | 0.84 |
| All six | Behaviour and rates, gain known | 0.25 | 0.19 | 0.18 |
| All six | Behaviour and rates, gain unknown | 0.57 | 0.54 | 0.49 |

Posterior width of the threshold:

| Coherences (%) | Data | 125 trials | 500 | 2,000 |
|---|---|---|---|---|
| 12.8 | Behaviour only | 0.93 | 0.94 | 0.93 |
| 12.8 | Behaviour and rates, gain known | 0.12 | 0.07 | 0.05 |
| 12.8 | Behaviour and rates, gain unknown | 0.52 | 0.47 | 0.46 |
| All six | Behaviour only | 0.93 | 0.74 | 0.73 |
| All six | Behaviour and rates, gain known | 0.06 | 0.03 | 0.02 |
| All six | Behaviour and rates, gain unknown | 0.46 | 0.46 | 0.43 |

- **With a known gain, firing rates make it unnecessary to know the threshold**: the rate at the decision pins the threshold, and `jll` narrows to 0.18.
- **With both the gain and the threshold unknown, the rates still help but much less**: `jll` narrows to 0.49.

### Posterior at the anchor

Six coherences, 2,000 trials, threshold known (the anchor experiment has a gain of 1):

| Data | `jll` median (quartiles) | `beta` median (quartiles) |
|---|---|---|
| Behaviour only | 0.2754 (0.2637 to 0.2872) | 0.9913 (0.9840 to 0.9994) |
| With rates, 1 neuron, gain known | 0.2596 (0.2573 to 0.2616) | 1.0019 (0.9999 to 1.0043) |
| With rates, 10 neurons, gain known | 0.2613 (0.2604 to 0.2621) | 0.9996 (0.9988 to 1.0004) |
| With rates, 10 neurons, gain unknown | 0.2632 (0.2611 to 0.2650) | 0.9975 (0.9957 to 0.9996) |

The true values are 0.2609 and 1. With rates, the posterior shrinks to a short segment of the ridge around the true value (panel d of the figure).

### Checks

- **Calibration.** Over the 84 fits, central 50% intervals cover the true value in 45% to 58% of test sets and central 90% intervals in 87% to 95%.
- **Convergence.** Width of `jll` for six coherences, 2,000 trials and ten neurons, against the number of training simulations:

| Design | 5,000 simulations | 10,000 | About 21,500 (three seeds) |
|---|---|---|---|
| Threshold known, gain known | 0.25 | 0.12 | 0.08, 0.10, 0.10 |
| Threshold known, gain unknown | 0.51 | 0.35 | 0.24, 0.36, 0.20 |
| Threshold free, gain known | 0.65 | 0.16 | 0.18, 0.09, 0.10 |
| Threshold free, gain unknown | 0.59 | 0.57 | 0.49, 0.54, 0.44 |

The estimators with rates are still improving with more simulations, and those with an unknown gain vary between seeds. The widths in this section are therefore upper bounds: the true posteriors are at least this narrow.

### Less idealised measurement

**Script and outputs:** `neural_checks.py`; `results/design/neural_checks_realism.csv` and `neural_checks_budget.csv`.

Recorded rates may contain activity the model does not describe, such as a sustained response to the choice targets. To represent this, each data set's rates are the model's rates times an unknown gain (0.5 to 2) plus an unknown offset (0 to 30 Hz), and spike counts are Poisson or overdispersed (variance twice the mean). The estimator is told neither the gain nor the offset. Six coherences, ten neurons per population unless stated, threshold known; each simulated parameter set is measured four times independently for training.

| Rate measurement | `jll` width, 500 trials | 2,000 trials |
|---|---|---|
| Unknown gain | 0.12 | 0.07 |
| Unknown gain and offset | 0.41 | 0.30 |
| Unknown gain and offset, overdispersed counts | 0.41 | 0.29 |
| Unknown gain and offset, rates at the decision only | 0.67 | 0.74 |
| Unknown gain and offset, 100 neurons | – | 0.20 |

- **An unknown gain costs nothing** once the estimator is trained on several measurements of each simulation.
- **An unknown offset is the real cost**: `jll` narrows to 0.30 instead of 0.07. This is still far below behaviour alone (0.93), but it needs both early rates and rates at the decision.
- **Overdispersed spike counts make no further difference.**

### Training budget of the estimators with an unknown gain

Six coherences, 2,000 trials, ten neurons, all rates. The training set is enlarged with a second, independent part of each bank, and with four independent measurements of every simulated parameter set.

| Threshold | Gain | About 21,500 parameter sets, 1 measurement | 21,500, 4 measurements | About 44,000, 1 measurement | 44,000, 4 measurements |
|---|---|---|---|---|---|
| Known | Unknown | 0.12 | 0.10 | 0.15 | 0.07 |
| Known | Known | – | – | 0.09 | – |
| Free | Unknown | 0.50 | 0.28 | 0.46 | 0.27 |
| Free | Known | – | – | 0.10 | – |

- **With a known threshold, the unknown-gain estimator has converged** at 0.07 to 0.15, the same as with a known gain. The 0.24 in the first table of this section was estimator noise.
- **With both threshold and gain unknown, repeated measurements matter and more parameter sets do not**: the width is 0.28 with four measurements at either bank size, against 0.50 and 0.46 with one. The 0.49 reported above is therefore too pessimistic.
- **Calibration.** Over these 19 fits, coverage of the central 50% interval of `jll` is 46% to 55% and of the 90% interval 88% to 94%.

### Interpretation

In the reduced model, behaviour determines only a growth rate and a gain per condition. A firing rate measures the state of the network directly: the early rate reflects the symmetric state, and the rate at the decision reflects the threshold. Each adds a number that behaviour does not provide, which is why rates remove the undetermined direction, and why the rate at the decision can stand in for knowledge of the threshold. This is an interpretation: it was not tested separately.

## Real data: behaviour of the monkeys of Roitman & Shadlen (2002)

**Script and outputs:** `roitman_behaviour.py`; `results/roitman/` and `results/roitman_behaviour.png`.

**Data:** the reaction-time trials of the two monkeys, as redistributed with PyDDM: 6,149 trials at the six coherences used throughout these notes (about 436 per coherence for monkey 1 and 589 for monkey 2). One trial with a reaction time below 100 ms is excluded. Accuracy at 3.2%, 6.4% and 12.8% coherence is 0.62, 0.74 and 0.93 for monkey 1 and 0.66, 0.81 and 0.95 for monkey 2; mean RT falls from 794 to 464 ms and from 854 to 392 ms.

**Simulations:** for each monkey, 50,000 parameter sets from the priors simulated with the monkey's own trial counts (about 22,600 valid sets each).

### Closest simulated data sets

This analysis uses no estimator. Each simulated data set is compared with the monkey's on accuracy and on the mean and five quantiles of correct RTs at each coherence. The distance is the root mean square difference, each feature in units of its spread over the simulations. The table describes the closest 1% of sets under four variants of the model; the last three use 20,000 further draws each.

| Monkey | Model variant | Best distance | `jll` IQR / prior IQR | Correlation of `jll` and `beta` | Non-decision time (ms), quartiles | Threshold (Hz), quartiles |
|---|---|---|---|---|---|---|
| 1 | Thesis priors (non-decision time 100–500 ms, threshold 15 Hz) | 0.19 | 1.07 | -0.56 | 113 to 154 | 15 |
| 1 | Non-decision time free from 0 | 0.14 | 0.87 | -0.66 | 0 to 43 | 15 |
| 1 | Non-decision time free, noise × √2 | 0.24 | 1.14 | -0.86 | 0 to 18 | 15 |
| 1 | Non-decision time free, threshold free (6–20 Hz) | 0.12 | 0.94 | -0.74 | 18 to 89 | 8.1 to 13.1 |
| 2 | Thesis priors (non-decision time 100–500 ms, threshold 15 Hz) | 0.41 | 1.02 | -0.55 | 113 to 144 | 15 |
| 2 | Non-decision time free from 0 | 0.27 | 0.99 | -0.71 | 0 to 0 | 15 |
| 2 | Non-decision time free, noise × √2 | 0.50 | 0.86 | -0.75 | 0 to 0 | 15 |
| 2 | Non-decision time free, threshold free (6–20 Hz) | 0.16 | 0.96 | -0.64 | 0 to 6 | 6.8 to 9.5 |

For scale, the median distance over all simulated sets is 1.26 to 1.36.

- **`jll` is not identified by either monkey's behaviour.** In every variant the closest sets span the prior range of `jll` (IQR ratio 0.86 to 1.14), with `jll` and `beta` negatively correlated (-0.55 to -0.86). This is the simulation result holding on real data.
- **With the thesis settings the model is too slow for the monkeys.** The closest sets have non-decision times at the lower end of the prior, and freeing the non-decision time drives it towards zero, which is not plausible for a saccadic response.
- **More noise does not help**: it lowers accuracy below the monkeys' and the fit gets worse.
- **A lower threshold does help.** With the threshold free, monkey 1 is fitted best with thresholds of about 8 to 13 Hz and non-decision times of about 20 to 90 ms. Monkey 2 needs thresholds at the bottom of the range and a non-decision time of zero.

### Best fits

Monkey 1, non-decision time and threshold free:

| Coherence (%) | Accuracy, data | Fit | Mean correct RT (ms), data | Fit | 0.1 quantile, data | Fit | 0.9 quantile, data | Fit |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.505 | 0.433 | 794 | 792 | 560 | 610 | 1108 | 1035 |
| 3.2 | 0.615 | 0.626 | 775 | 760 | 551 | 561 | 1048 | 972 |
| 6.4 | 0.739 | 0.745 | 735 | 758 | 533 | 561 | 955 | 1006 |
| 12.8 | 0.933 | 0.936 | 662 | 696 | 481 | 532 | 829 | 894 |
| 25.6 | 0.995 | 0.995 | 560 | 571 | 413 | 461 | 701 | 691 |
| 51.2 | 1.000 | 1.000 | 464 | 434 | 363 | 366 | 588 | 512 |

Monkey 2, non-decision time and threshold free:

| Coherence (%) | Accuracy, data | Fit | Mean correct RT (ms), data | Fit | 0.1 quantile, data | Fit | 0.9 quantile, data | Fit |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.496 | 0.486 | 854 | 835 | 509 | 542 | 1128 | 1169 |
| 3.2 | 0.662 | 0.672 | 830 | 824 | 493 | 564 | 1106 | 1143 |
| 6.4 | 0.805 | 0.808 | 774 | 786 | 483 | 527 | 1040 | 1098 |
| 12.8 | 0.947 | 0.935 | 684 | 702 | 403 | 491 | 942 | 971 |
| 25.6 | 0.995 | 1.000 | 529 | 538 | 325 | 399 | 731 | 686 |
| 51.2 | 1.000 | 1.000 | 392 | 382 | 276 | 301 | 569 | 468 |

- **Monkey 1 is fitted adequately**: accuracy within 0.02 except at zero coherence, where it is chance in both, and mean RT within 35 ms. The model's fastest responses are 30 to 50 ms too slow at most coherences.
- **Monkey 2 is fitted in its means but not in its fast responses**: the 0.1 quantile is 25 to 90 ms too slow, and the fit requires the lowest thresholds allowed with no non-decision time. This monkey's RT distributions are broader than the model produces.

### Posterior from the estimator

The neural posterior estimator was trained on all 14 features per coherence with the thesis priors and applied to each monkey (three seeds).

| Monkey | `jll` width (three fits) | `beta` width | Correlation of `jll` and `beta` | Non-decision time, median (ms) | Observed features inside the 95% predictive interval |
|---|---|---|---|---|---|
| 1 | 0.99, 1.01, 1.06 | 0.45, 0.51, 0.58 | -0.85, -0.87, -0.95 | 102 | 37 of 72 |
| 2 | 0.74, 1.06, 0.76 | 0.29, 0.50, 0.38 | -0.82, -0.90, -0.92 | 101 | 4 of 72 |

- **The posterior runs along a ridge across the prior range of `jll`**, close to the theoretical iso-λ curve through its median (panel a of the figure).
- **The estimator is not reliable here.** It places the non-decision time at the prior's lower bound, and data simulated from the posterior are slower than the monkeys', grossly so for monkey 2. An estimator trained on simulations is not expected to behave well on data the model cannot produce; the closest-set analysis above is the one to rely on.
- **On held-out simulations the same estimators are calibrated** (coverage 47% to 52% for 50% intervals and 87% to 92% for 90% intervals), so the failure comes from the mismatch between model and data.

## Real data: behaviour and LIP firing rates (Steinemann et al., 2024)

**Script and outputs:** `steinemann_lip.py`; `results/steinemann/` and `results/steinemann_lip.png`.

**Data:** eight sessions from two monkeys (M and J), with 1,696 to 2,894 reaction-time trials each at the six coherences, and 9 to 34 simultaneously recorded LIP neurons whose response fields cover the contralateral choice target (Zenodo record 13207505). Mean RT falls from about 1077 ms at zero coherence to 475 ms at 51.2%. About two thirds of the trials contain a brief, weak motion pulse.

**Model settings:** threshold free between 5 and 20 Hz and non-decision time free from 0, as the first real-data analysis required. 50,000 parameter sets, of which 22,568 are valid.

**Method:** the simulated data sets closest to each session, as in the previous section. Behaviour is compared on accuracy and the mean and five quantiles of correct RTs. Firing rates are compared on 24 numbers per session: at each coherence, the population's rate 200 to 300 ms after motion onset when the motion points towards or away from its target, and 100 to 50 ms before the saccade when its target is or is not chosen. These are matched to the model's early rates of the two populations and to its winner's and loser's rates at the decision. The 24 rates are standardised, which removes any gain and offset. Distances are in units of each feature's spread over the simulations.

### Results by session

| Session | Monkey | Trials | Behaviour: best distance | `jll` IQR / prior IQR | Correlation of `jll` and `beta` | Threshold (Hz), quartiles | Non-decision time (ms), quartiles | With rates: `jll` IQR ratio | `jll` median | Behaviour distance of the best set | Rate distance of the best set | No-pulse trials: behaviour | With rates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | M | 1696 | 0.32 | 0.98 | -0.73 | 6.0 to 8.6 | 0 to 42 | 0.63 | 0.290 | 3.74 | 6.1 | 1.10 | 0.75 |
| M2 | M | 2256 | 0.28 | 1.15 | -0.75 | 5.7 to 7.2 | 0 to 46 | 0.68 | 0.260 | 0.50 | 4.9 | 1.09 | 0.83 |
| M3 | M | 1859 | 0.26 | 1.14 | -0.72 | 5.7 to 7.7 | 0 to 48 | 0.78 | 0.265 | 0.42 | 4.1 | 1.09 | 0.74 |
| M4 | M | 2076 | 0.26 | 1.03 | -0.71 | 5.7 to 8.0 | 0 to 49 | 0.81 | 0.285 | 0.67 | 2.3 | 0.96 | 0.95 |
| M5 | M | 1797 | 0.30 | 0.98 | -0.71 | 6.1 to 9.5 | 0 to 52 | 0.80 | 0.262 | 0.46 | 1.7 | 1.13 | 0.90 |
| J6 | J | 2449 | 0.10 | 1.08 | -0.78 | 7.8 to 14.6 | 30 to 120 | 0.68 | 0.260 | 0.31 | 3.3 | 1.16 | 0.96 |
| J7 | J | 2799 | 0.19 | 1.04 | -0.69 | 6.4 to 9.4 | 0 to 78 | 0.77 | 0.285 | 1.02 | 2.7 | 0.98 | 0.92 |
| J8 | J | 2894 | 0.18 | 0.97 | -0.65 | 6.0 to 8.8 | 0 to 69 | 0.74 | 0.261 | 0.56 | 3.5 | 0.97 | 0.80 |

The median behaviour distance over all simulated sets is 0.50 to 0.75.

### Behaviour

- **`jll` is not identified in any of the eight sessions.** The sets that fit the behaviour best span the prior range of `jll` (IQR ratio 0.97 to 1.15), with `jll` and `beta` negatively correlated (-0.65 to -0.78). Trials without a pulse give the same result (0.96 to 1.16).
- **The behaviour is fitted well** (best distances 0.10 to 0.32), **but with settings that are hard to interpret**: thresholds near the bottom of the allowed range and non-decision times near zero in seven of the eight sessions. As with the monkeys of Roitman & Shadlen, the model needs all of the reaction time for its decision process.

### Firing rates

- **Adding the rates narrows `jll` in every session, to 0.63 to 0.81 of its prior range** (0.74 to 0.96 on trials without a pulse).
- **This narrowing is not reliable evidence**, for three reasons:
  - **The model does not reproduce the recorded rates.** The best sets are 1.7 to 6.1 units from the data in rates, against 0.10 to 0.32 in behaviour. The standardised profile has the right overall shape (panel c of the figure; correlations of 0.93 to 0.99), but the data lie outside the range the model spans.
  - **Fitting the rates costs the fit to behaviour.** The behaviour distance of the best set rises to 0.31 to 3.74, and in three sessions the selected sets have non-decision times of 220 to 420 ms and nearly flat chronometric curves (panel d).
  - **The implied `jll` is not consistent across sessions of the same monkey**: medians of 0.260 to 0.290 for monkey M and 0.260 to 0.285 for monkey J.
- **The method itself has little power to use rates.** On 300 synthetic sessions generated from the model (250 trials per coherence, 15 neurons, random gain and offset), the same analysis gives a `jll` range of 0.95 (quartiles 0.85 to 1.03) from behaviour and 0.88 (0.79 to 0.95) with rates, and the median `jll` of the closest sets explains 12% and 19% of the variance of the true value. The real sessions narrow more than this, which points to the mismatch above and not to information in the rates.

### Secondary check: a neural posterior estimator

`steinemann_lip.py posterior` trains posterior estimators on the same simulations, with a non-decision time drawn between 0 and 500 ms and rates measured as spike counts from 15 neurons with a random gain and offset, then standardised as the data are. Two estimators (seeds) are trained for each input set and trial count.

- **When the model is true, rates narrow `jll` under this measurement.** On 1,000 held-out simulated sessions, the posterior of `jll` has 0.85 to 0.87 of the prior range from behaviour and 0.51 to 0.63 with rates (0.63 at 250 trials per coherence, 0.52 at 500), and it is calibrated (its 50% and 90% intervals contain the truth in 0.46 to 0.50 and 0.87 to 0.90 of cases). The estimator uses the rates far better than the closest-set comparison (0.88), but the gain is smaller than in the idealised study (0.07 to 0.30). The two differ in several ways whose separate effects were not measured: here the threshold, the gain and the offset are all unknown, each rate comes from half of 250 to 500 trials, and the threshold range is wider.
- **On the monkeys' sessions the estimator cannot be trusted.**
  - **Its two seeds disagree**: the width of the `jll` posterior differs between them by up to 1.16 of the prior range (median difference 0.17).
  - **Its posteriors sit on the edge of the prior**: the median threshold is within 0.1 Hz of the 5 Hz bound in 11 of 16 cases, and `jll` is at its lower bound of 0.25 in most sessions of monkey M.
  - **Data simulated from the posteriors do not match the sessions**: 20 to 35 of 41 behavioural features and 5 to 17 of 24 rates fall inside the 95% predictive interval.

| Session | Behaviour: `jll` IQR ratio (two seeds) | `jll` median (two seeds) | With rates: `jll` IQR ratio (two seeds) | `jll` median (two seeds) | Threshold median (Hz), first seed | Behavioural features inside the predictive interval | Rates inside |
|---|---|---|---|---|---|---|---|
| M1 | 0.06, 0.00 | 0.251, 0.250 | 0.06, 0.00 | 0.253, 0.250 | 5.0 | 26 of 41 | 5 of 24 |
| M2 | 0.14, 0.00 | 0.252, 0.250 | 0.00, 0.12 | 0.250, 0.250 | 5.0 | 30 of 41 | 7 of 24 |
| M3 | 0.05, 0.00 | 0.251, 0.250 | 1.17, 0.42 | 0.266, 0.253 | 5.0 | 21 of 41 | 16 of 24 |
| M4 | 0.04, 0.00 | 0.251, 0.250 | 1.35, 0.19 | 0.267, 0.253 | 5.0 | 21 of 41 | 16 of 24 |
| M5 | 0.09, 0.01 | 0.251, 0.250 | 0.55, 0.11 | 0.259, 0.251 | 5.1 | 28 of 41 | 14 of 24 |
| J6 | 0.94, 0.37 | 0.278, 0.297 | 0.19, 0.67 | 0.252, 0.261 | 5.5 | 35 of 41 | 17 of 24 |
| J7 | 0.74, 0.54 | 0.262, 0.255 | 0.30, 0.00 | 0.269, 0.250 | 5.0 | 31 of 41 | 6 of 24 |
| J8 | 0.48, 0.25 | 0.256, 0.253 | 0.13, 0.17 | 0.252, 0.253 | 5.3 | 20 of 41 | 12 of 24 |

As with the monkeys of Roitman & Shadlen, these posteriors are not evidence about `jll` in either direction.

**Conclusion.** The behavioural claim is confirmed in eight further sessions from two more monkeys. The claim that firing rates identify `jll` could not be tested on these data. The closest-set comparison is too coarse to use rates even when the model is true. The posterior estimator has the power (it narrows `jll` to 0.51 to 0.63 on simulated sessions of this size) but is unreliable on data the model does not reproduce, and the model does not reproduce the recorded rates.

## Limitations

- **One summary statistic at one coherence defines the calibrated ridge.** The agreement of the RT and accuracy calibrations and the validation across coherences check how far it generalises.
- **The power figures are extrapolations** from a single χ² value per point.
- **The recovery experiment uses a single coherence (15%)**, at which accuracy is at ceiling for a fifth of the prior.
- **Modelling choices not varied here**: the starting state (resting state, no trial-to-trial variability), the threshold on the gating variable, and the noise amplitude.
- **The speed–accuracy manipulation is modelled as a change of threshold only**, with every other parameter shared between conditions. Other mechanisms, such as a change of background input, were not tested.
- **Posteriors use 14 summary features per condition.** Features that use more of the RT distributions could identify more.
- **Each design was fitted once.** Repeated fits differ by about 0.015 (SD), and by more for the estimator with two known random thresholds.
- **A calibrated estimator bounds the posterior width from above.** The convergence checks cover seven designs; the others were not checked.
- **The real-data analysis fixes every parameter that the thesis fixes** (stimulus gain, noise amplitude, time constants). Wong & Wang tuned these to the same monkeys with a different numerical scheme, so they may no longer be the best values.
- **The closest-set analysis is a coarse substitute for a posterior**: it depends on the features compared and on the fraction of sets kept, and it has little power to use firing rates.
- **The mapping from model rates to LIP rates is rough.** The windows (200 to 300 ms after motion onset, 100 to 50 ms before the saccade) are fixed by hand, early rates use only trials with reaction times of 400 ms or more, and LIP activity has components the model lacks (a dip after motion onset, a response to the choice targets).
- **The neural measurement model is simple.** Every recorded neuron fires at an affine function of its population's rate, with Poisson or overdispersed noise. Differences between neurons, correlated variability, response latencies and time-varying components that the model lacks are not represented.
- **Firing rates are summarised by four numbers per coherence.** Time courses of the rates were not used.
- **The conditional posteriors are slices of an estimated four-dimensional density**, which is less reliable than its marginals.

## What changed from the earlier results

The earlier version of these notes used the numerics of the thesis code: single precision, a noise update with a stationary SD of 0.0163 nA instead of 0.0141, starting values drawn from 0 to 0.1, and the C library's random numbers.

- **Same conclusions:** iso-λ points differ in behaviour; a tilted ridge matches mean behaviour closely; RT distributions and firing rates separate the points; fixing `jll` or `beta` makes the other recoverable.
- **Scaling explains less.** With the thesis numerics, z-scoring raised the R² of `jll` from 0.18 to 0.67, which suggested that the poor recovery in the thesis was mostly a training artefact. With the present simulator it rises from 0.10 to 0.28, and the trade-off with `beta` is the main limit.
- **Accuracy is higher**: 0.96 at 12.8% coherence at the anchor, against 0.90 before, because the noise is weaker and trials no longer start from random states.
- **Thesis configuration.** With the thesis numerics, four candidate settings (threshold 10 or 15 Hz, `I0` 0.3255 or 0.329) all gave R² of 0.14 to 0.21 for `jll` and 0.72 to 0.79 for `beta` without scaling. The published values therefore could not identify the settings behind the thesis data.
