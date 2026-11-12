"""Constants of the extended reduced Wong & Wang (2006) model.

This module is the single source of truth: the Cython simulator, the pure-Python
reference implementation and the theory module all read their values from here.

Units follow the simulator: time in ms, currents in nA, firing rates in Hz.
Values are those of Wong & Wang (2006, J Neurosci 26:1314) as listed in Table 4.1 of
Sicurella's PhD thesis (Cardiff University, 2024).
"""

# Input-output function H(x) = (A*x - B) / (1 - exp(-D*(A*x - B)))
A = 270.0  #: Hz/nA
B = 108.0  #: Hz
D = 0.154  #: s

#: Kinetic parameter of the NMDA gating variable, per second and per millisecond.
GAMMA_PER_S = 0.641
GAMMA = GAMMA_PER_S / 1000

TAU_S = 100.0  #: NMDA gating time constant (ms)
TAU_NOISE = 2.0  #: noise (AMPA) time constant (ms)

J_EXT = 0.00052  #: stimulus input strength (nA/Hz)
MU0 = 15.0  #: stimulus input rate at zero coherence (Hz)

I0 = 0.3255  #: background current (nA); multiplied by ``beta`` in the extended model
#: The noise amplitude is tied to the background current: ``sigma_noise = I0 / NOISE_RATIO`` (0.02 nA).
#: ``sigma_noise`` is the amplitude in the noise equation of Wong & Wang (2006); the stationary
#: standard deviation of each noise current is ``sigma_noise / sqrt(2)``.
NOISE_RATIO = 16.275

DT = 1.0  #: integration step (ms)
MAX_TIME = 2500.0  #: maximum decision time (ms); trials with no crossing by then are non-decisions
RATE_WINDOW = 100.0  #: window (ms) after stimulus onset over which early firing rates are recorded
THRESHOLD = 15.0  #: decision threshold (Hz), see ``docs/model.md`` for where it is applied

#: Reference parameter set of Wong & Wang (2006).
REFERENCE_JLL = 0.2609  #: self-excitation (nA)
REFERENCE_JLR = 0.0497  #: cross-inhibition (nA)
REFERENCE_BETA = 1.0  #: background-current modulation

#: Order of the columns of every parameter array in this package.
PARAMETER_NAMES = ("jll", "jlr", "ndt", "beta")

#: Uniform prior bounds used for parameter recovery, as ``(low, high)``.
#: ``ndt`` is the non-decision time in ms.
PRIORS = {
    "jll": (0.25, 0.30),
    "jlr": (0.0, 0.25),
    "ndt": (100.0, 500.0),
    "beta": (0.95, 1.05),
}
