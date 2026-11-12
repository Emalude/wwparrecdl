"""Check that the posterior estimators, not just the data, are not what limits identification.

A trained estimator can be calibrated and still wider than the true posterior if it has
not extracted all the information. For three key designs (six coherences, 2,000 trials)
this script retrains the estimator with 5,000 and 10,000 simulations and with all of
them under three seeds. If widths have stopped shrinking with the number of
simulations, more simulations would not change the conclusions; the spread over seeds
shows how much a single fit can be trusted.

    python experiments/estimator_checks.py

Needs the banks of design_bank.py and threshold_design.py. Writes
results/design/estimator_checks.csv. About 15 minutes on 10 cores.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import posterior_design
import threshold_design

from wwparrecdl import constants as c

OUT = Path(__file__).resolve().parent / "results" / "design"
BASE_SEED = 20261116
N_TEST = 1000
BUDGETS = (5000, 10000, None)  # None: every simulation
SEEDS_AT_FULL_BUDGET = (0, 1, 2)
COHERENCE_SET, N_TRIALS = "all six", 2000


def problems():
    """Name -> (parameter names, low, high, theta, x) of each design checked."""
    bank = posterior_design.load_bank()
    low = np.array([c.PRIORS[name][0] for name in c.PARAMETER_NAMES])
    high = np.array([c.PRIORS[name][1] for name in c.PARAMETER_NAMES])
    result = {"one threshold (15 Hz), known": (
        list(c.PARAMETER_NAMES), low, high, bank["parameters"],
        posterior_design.design_inputs(bank["features"], bank, COHERENCE_SET, N_TRIALS, (15.0,)))}

    data = np.load(threshold_design.BANK)
    valid = data["valid"]
    arrays = (data["parameters"][valid], data["thresholds"][valid], data["features"][valid],
              np.round(data["coherences"] * 100, 1).tolist(), data["trial_counts"].tolist())
    for scenario in ("two conditions, thresholds known", "two conditions, thresholds free"):
        result[scenario] = threshold_design.scenario_data(scenario, COHERENCE_SET, N_TRIALS, *arrays)
    return result


def fit(job):
    import torch

    from wwparrecdl.inference import fit_posterior, posterior_metrics

    name, budget, seed, (names, low, high, theta, x) = job
    torch.set_num_threads(1)
    start = time.time()
    stop = len(theta) if budget is None else N_TEST + budget
    posterior = fit_posterior(theta[N_TEST:stop], x[N_TEST:stop], low, high, seed=BASE_SEED + seed)
    metrics = posterior_metrics(posterior.sample(x[:N_TEST], 1000), theta[:N_TEST], theta)
    row = dict(design=name, n_simulations=stop - N_TEST, seed=seed, epochs=posterior.epochs,
               log_posterior_at_truth=float(posterior.log_prob(theta[:N_TEST], x[:N_TEST]).mean()),
               minutes=(time.time() - start) / 60)
    for parameter in ("jll", "beta"):
        k = names.index(parameter)
        row[f"{parameter}_iqr_ratio"] = float(metrics["iqr_ratio"][k])
        row[f"{parameter}_coverage_50"] = float(metrics["coverage_50"][k])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2), help="number of processes")
    args = parser.parse_args()
    jobs = []
    for name, problem in problems().items():
        jobs += [(name, budget, 0, problem) for budget in BUDGETS if budget is not None]
        jobs += [(name, None, seed, problem) for seed in SEEDS_AT_FULL_BUDGET]
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.DataFrame(list(pool.map(fit, jobs)))
    df.to_csv(OUT / "estimator_checks.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(df.drop(columns="minutes").to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
