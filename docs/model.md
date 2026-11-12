# Model and implementation

## Equations

The model is the two-variable reduction of Wong & Wang (2006). Two populations, selective for the two motion directions, are each described by an NMDA gating variable $S_i$. Population 1 is the one favoured by the stimulus when coherence is positive.

The input current to each population is

$$x_1 = J_{ll} S_1 - J_{lr} S_2 + J_{ext}\,\mu_0\,(1 + c) + \beta I_0 + I_{noise,1}$$

$$x_2 = J_{ll} S_2 - J_{lr} S_1 + J_{ext}\,\mu_0\,(1 - c) + \beta I_0 + I_{noise,2}$$

where $c$ is the motion coherence as a fraction. The firing rate is

$$r_i = H(x_i) = \frac{a x_i - b}{1 - \exp[-d\,(a x_i - b)]}$$

and the gating variables follow

$$\frac{dS_i}{dt} = -\frac{S_i}{\tau_S} + (1 - S_i)\,\gamma\,r_i .$$

Each noise current is an Ornstein–Uhlenbeck process driven by white noise $\eta_i$, as in Wong & Wang (2006):

$$\tau_{noise}\,\frac{dI_{noise,i}}{dt} = -I_{noise,i} + \eta_i(t)\,\sqrt{\tau_{noise}}\;\sigma_{noise}, \qquad \sigma_{noise} = \frac{I_0}{16.275} .$$

Its stationary standard deviation is $\sigma_{noise}/\sqrt{2}$ and its correlation time is $\tau_{noise}$.

Two parameters extend the original model:

- **`beta`** multiplies the background current $I_0$. It does not scale the noise.
- **`ndt`**, the non-decision time, is added to the decision time of every decided trial.

## Parameters

Free parameters, with the uniform priors used for recovery (`constants.PRIORS`):

| Name | Symbol | Meaning | Reference value | Prior |
|---|---|---|---|---|
| `jll` | $J_{ll}$ | Self-excitation (nA) | 0.2609 | 0.25 to 0.30 |
| `jlr` | $J_{lr}$ | Cross-inhibition (nA) | 0.0497 | 0 to 0.25 |
| `ndt` | $\tau_{nd}$ | Non-decision time (ms) | 0 | 100 to 500 |
| `beta` | $\beta$ | Background-current modulation | 1 | 0.95 to 1.05 |

Constants (`wwparrecdl.constants`):

| Name | Symbol | Value |
|---|---|---|
| `A`, `B`, `D` | $a$, $b$, $d$ | 270 Hz/nA, 108 Hz, 0.154 s |
| `GAMMA` | $\gamma$ | 0.641 per second (6.41e-4 per ms) |
| `TAU_S` | $\tau_S$ | 100 ms |
| `TAU_NOISE` | $\tau_{noise}$ | 2 ms |
| `J_EXT` | $J_{ext}$ | 5.2e-4 nA/Hz |
| `MU0` | $\mu_0$ | 15 Hz |
| `I0` | $I_0$ | 0.3255 nA |
| `NOISE_RATIO` | $I_0 / \sigma_{noise}$ | 16.275, so $\sigma_{noise}$ = 0.02 nA |
| `THRESHOLD` | $\theta$ | 15 Hz |
| `DT` | $\Delta t$ | 1 ms |
| `MAX_TIME` | | 2500 ms |

## How a trial is simulated

1. **Starting state.** Both gating variables start at the resting state of the network before stimulus onset: the lowest symmetric fixed point of the noiseless model without stimulus input (`wwparrecdl.resting_state`, 0.103 at the reference parameters). The noise currents are drawn from their stationary distribution. The stimulus is on from time zero.
2. **Update.** Each step computes the currents and rates from the current state, advances the gating variables with the Euler method, and advances the noise currents with the exact Ornstein–Uhlenbeck update (see below).
3. **Decision.** After each step both gating variables are compared with the threshold. The trial ends at the first step at which either reaches it, and the population with the larger value wins.
4. **Output.** The reaction time is the time of that step after stimulus onset plus `ndt`, in ms. `choices` is 1 if population 1 won, 0 if population 2 won and −1 for a non-decision, whose time is `max_time` (2500 ms).

A trial is a **non-decision** in two cases: neither population reaches the threshold within `max_time`, or the starting state is already at or above the threshold. In the second case the network has committed before the stimulus arrives, so no choice is driven by the stimulus. With the priors above this happens for 8% of parameter sets at a threshold of 15 Hz, at high `jll`, low `jlr` and high `beta`, where the low resting state does not exist or lies above the threshold.

## Numerical scheme

- **The noise follows the published equation exactly.** Over a step $\Delta t$ the noise current is updated as $I \leftarrow I\,e^{-\Delta t/\tau_{noise}} + s\,\sqrt{1 - e^{-2\Delta t/\tau_{noise}}}\;\xi$ with $\xi \sim N(0, 1)$ and $s = \sigma_{noise}/\sqrt{2}$, the stationary standard deviation of the equation above (0.0141 nA). Its statistics therefore do not depend on the step.
- **The threshold acts on the gating variable.** A threshold of $\theta$ Hz is converted to $S_\theta = \theta\gamma\tau_S / (1 + \theta\gamma\tau_S)$, the value of $S$ held steady by a rate of $\theta$: 0.4902 at 15 Hz and 0.3906 at 10 Hz (`theory.threshold_gating`). The instantaneous rate $H(x)$ of the winner at the crossing is higher than $\theta$, because the input is still growing.
- **Trials end before the attractor.** The decision attractor lies at $S$ of 0.6 to 0.7, so the winner's rate at decision is below its attractor rate (`theory.winner_attractor_rate`).
- **The 1 ms step is converged.** With steps of 1, 0.5 and 0.25 ms, accuracy stays within 0.006 and the 0.1, 0.5 and 0.9 quantiles of correct reaction times within 0.8% of the values at 0.1 ms, with no trend across steps (`experiments/timestep_convergence.py`, 40,000 trials per condition). The step is the `dt` argument.
- **Arithmetic is double precision**, and the extension is compiled without fused multiply-add so that results do not depend on the compiler.
- **Random numbers come from a NumPy bit generator** (PCG64 by default), with Gaussian variates from the polar Box–Muller method. A seed gives the same random stream on every platform. Across platforms, results can differ only through the last-bit rounding of the C library's `exp` and `log`.
- **There is no global state.** Each call owns its generator and releases the GIL, so calls can run in parallel threads.
- **A pure-Python reference** (`wwparrecdl.reference.simulate_trial`) performs the same operations on the same random stream. The test suite checks that it returns exactly the same times and choices as the fast simulator.

The thesis code differed in several of these points; [CHANGELOG.md](../CHANGELOG.md) lists the differences.

## Theory

`wwparrecdl.theory` analyses the model in seconds, nA and Hz.

### Normal form

- **Symmetric fixed points.** At zero coherence, states with $S_1 = S_2 = S^*$ satisfy $-S^*/\tau_S + (1 - S^*)\,\gamma\,H(x^*) = 0$ with $x^* = (J_{ll} - J_{lr})\,S^* + \beta I_0 + J_{ext}\mu_0$.
- **Growth rate of the decision mode.** Linearising around the lowest symmetric fixed point, the difference $u = S_1 - S_2$ grows at rate $\lambda = g\,(J_{ll} + J_{lr}) - 1/\tau_S - \gamma H(x^*)$, with effective gain $g = (1 - S^*)\,\gamma\,H'(x^*)$.
- **Background current.** $I_0$ enters only through $\beta I_0$, so changing $I_0$ is equivalent to rescaling `beta` (apart from the noise amplitude, which is tied to $I_0$).
- **Resting state.** `symmetric_fixed_points(..., stimulus_current=0)` gives the fixed points before stimulus onset; the lowest one is the starting state of the simulator.

### Noise-averaged transfer function

The noise currents are fifty times faster than the gating variables, which therefore respond to the average of $H$ over the noise:

$$\bar H(x) = \mathrm{E}\left[H(x + n)\right], \qquad n \sim N(0, s^2), \quad s = \sigma_{noise}/\sqrt{2} .$$

Because $H$ is convex, $\bar H > H$: noise raises the symmetric state and the growth rate. At the reference point $S^*$ goes from 0.171 to 0.202 and $\lambda$ from 1.25 to 2.20 per second. Every function above takes a `noise_sd` argument that replaces $H$ by $\bar H$ (`theory.mean_rate`).

### Reduced model of the decision

Linearising the noise-averaged model, the decision mode follows

$$\frac{du}{dt} = \lambda\,u + g\,\left(2 J_{ext}\mu_0\,c + n_1 - n_2\right),$$

and a decision is made when $|u|$ reaches $\theta_u = 2\,(S_\theta - S^*)$, with $S_1 + S_2$ held at its symmetric value. The fast noise $n_1 - n_2$ is replaced by white noise with the same integrated autocovariance, $4 s^2 \tau_{noise}$.

Dividing $u$ by $\theta_u$ leaves two numbers: the growth rate $\lambda$ and the gain $k = g/\theta_u$, which scales the stimulus and the noise alike. **In the reduced model, behaviour depends on `jll` and `beta` only through $\lambda$ and $k$.** Accuracy and mean decision times follow from the first-passage problem of this process, which `theory.first_passage` solves numerically; `theory.decision_statistics` returns them for a parameter set.

Two consequences, tested in `experiments/theory_ridge.py`:

- **The ridge.** Changing `jll` and compensating with `beta` can keep $\lambda$ constant, which keeps behaviour nearly unchanged: this is the identifiability ridge.
- **Why the ridge is not exact.** $k$ changes along it (by about a third between `jll` = 0.25 and 0.30), and noise-driven decisions at low coherence and stimulus-driven decisions at high coherence depend on $k$ differently. A `beta` that equalises reaction times at one coherence therefore leaves a difference at others.

The reduced model ignores the relaxation from the resting state to the symmetric state and all nonlinear terms, so it is an approximation: at the reference point it predicts accuracy within 0.05 and mean decision time within 6%.

## References

- Wong, K.-F. & Wang, X.-J. (2006). A recurrent network mechanism of time integration in perceptual decisions. *Journal of Neuroscience*, 26(4), 1314–1328.
- Roxin, A. & Ledberg, A. (2008). Neurobiological models of two-choice decision making can be reduced to a one-dimensional nonlinear diffusion equation. *PLoS Computational Biology*, 4(3), e1000046.
