"""Simulate a bank of parameter sets under many experimental designs.

Each parameter set drawn from the priors is simulated at six coherences with up to 2,000
trials per coherence; summary features are stored for the first 125, 250, 500, 1,000 and
2,000 trials. The design study (posterior_design.py) trains posterior estimators on
subsets of these conditions, so every design is compared on the same parameter sets.

Parameter sets that cannot perform the task are excluded: a pilot of 200 trials at zero
coherence removes those with 35% or more non-decisions before the full simulation, and
the final criterion (``valid``) is fewer than 20% non-decisions at zero coherence.

    python experiments/design_bank.py --threshold 15
    python experiments/design_bank.py --threshold 10

Writes results/design/bank_thr{threshold}.npz. Both thresholds use the same parameter
sets, so they can be combined into a two-condition design. About 20 minutes each on
10 cores.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

from wwparrecdl import constants as c
from wwparrecdl.datasets import sample_prior, simulate_design_features, simulate_features
from wwparrecdl.features import FEATURE_NAMES

OUT = Path(__file__).resolve().parent / "results" / "design"
BASE_SEED = 20261112
N_DRAWS = 50000
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
TRIAL_COUNTS = [125, 250, 500, 1000, 2000]
PILOT_TRIALS = 200
PILOT_MAX_NONDECISION = 0.35
MAX_NONDECISION = 0.2


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threshold", type=float, default=c.THRESHOLD, help="decision threshold (Hz)")
    parser.add_argument("--n-draws", type=int, default=N_DRAWS, help="parameter sets drawn from the priors")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of threads")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # Parameters depend only on the base seed, so every threshold uses the same sets.
    parameters = sample_prior(args.n_draws, np.random.default_rng([BASE_SEED, 0]))
    stream = [BASE_SEED, 1, round(args.threshold * 100)]
    nondecision = FEATURE_NAMES.index("nondecision_rate")

    pilot = simulate_features(parameters, PILOT_TRIALS, 0.0, threshold=args.threshold, workers=args.workers,
                              seeds=np.random.SeedSequence([*stream, 0]).spawn(args.n_draws))
    passed = pilot[:, nondecision] < PILOT_MAX_NONDECISION
    print(f"pilot: {passed.sum()} of {args.n_draws} parameter sets pass ({(time.time() - start) / 60:.1f} min)",
          flush=True)

    seeds = np.random.SeedSequence([*stream, 1]).spawn(args.n_draws)
    features = np.full((args.n_draws, len(COHERENCES), len(TRIAL_COUNTS), len(FEATURE_NAMES)), np.nan, np.float32)
    features[passed] = simulate_design_features(
        parameters[passed], COHERENCES, TRIAL_COUNTS, threshold=args.threshold, workers=args.workers,
        seeds=[seed for seed, keep in zip(seeds, passed) if keep])
    valid = passed & (features[:, COHERENCES.index(0.0), -1, nondecision] < MAX_NONDECISION)

    path = OUT / f"bank_thr{args.threshold:g}.npz"
    np.savez_compressed(path, parameters=parameters, features=features, valid=valid, passed_pilot=passed,
                        coherences=np.array(COHERENCES), trial_counts=np.array(TRIAL_COUNTS),
                        feature_names=np.array(FEATURE_NAMES), parameter_names=np.array(c.PARAMETER_NAMES),
                        threshold=args.threshold)
    print(f"wrote {path.name}: {valid.sum()} valid parameter sets ({(time.time() - start) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
