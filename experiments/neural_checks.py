"""Two checks of the firing-rate result of neural_design.py.

Both use six coherences and all four firing rates.

``realism``: a less idealised measurement of the rates. Recorded rates are the model's
rates times an unknown gain (0.5 to 2), plus an unknown offset (0 to 30 Hz) standing for
activity the model does not describe, with spike counts that are Poisson or overdispersed
(variance twice the mean). The estimator is told neither the gain nor the offset.

``budget``: larger training sets for the estimators with an unknown gain, which had not
converged. The training set is enlarged in two ways: a second part of each bank
(``neural_design.py simulate --part 1``), and several independent measurements (gain,
offset and spike counts) of every simulated parameter set.

    python experiments/neural_checks.py realism      # about 30 minutes on 10 cores
    python experiments/neural_checks.py budget       # about 60 minutes; needs part 1 of the banks

Writes results/design/neural_checks_realism.csv and neural_checks_budget.csv.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import neural_design as nd
import numpy as np
import pandas as pd

from wwparrecdl import constants as c
from wwparrecdl.features import FEATURE_NAMES, RATE_FEATURE_NAMES

BASE_SEED = 20261118
N_TEST = 1000
COHERENCE_SET = "all six"
OFFSET_RANGE = (0.0, 30.0)  # Hz, added to the recorded rates
DEFAULTS = dict(threshold="known", gain="unknown", offset="none", fano=1.0, rates="all", n_neurons=10,
                n_trials=2000, parts=(0,), replicas=1)


def realism_scenarios():
    result = []
    for n_trials in (500, 2000):
        base = dict(DEFAULTS, n_trials=n_trials, replicas=4)
        result += [dict(base), dict(base, offset="unknown"), dict(base, offset="unknown", fano=2.0),
                   dict(base, offset="unknown", rates="decision")]
    result.append(dict(DEFAULTS, replicas=4, offset="unknown", n_neurons=100))
    return result


def budget_scenarios():
    result = []
    for threshold in ("known", "free"):
        base = dict(DEFAULTS, threshold=threshold)
        result += [dict(base, parts=parts, replicas=replicas) for parts in ((0,), (0, 1)) for replicas in (1, 4)]
        result.append(dict(base, gain="known", parts=(0, 1)))
    return result


def build(scenario, index):
    """Inference problem of one scenario: test and training sets of parameters and data."""
    bank = nd.load_bank("fixed" if scenario["threshold"] == "known" else "random", scenario["parts"])
    columns = [bank["coherences"].index(value) for value in nd.COHERENCE_SETS[COHERENCE_SET]]
    level = bank["trial_counts"].index(scenario["n_trials"])
    selected = [RATE_FEATURE_NAMES.index(name) for name in nd.RATE_SETS[scenario["rates"]]]
    behaviour = bank["features"][:, columns, level, :]
    rates = bank["rates"][:, columns, level, :].astype(float)
    nondecision = behaviour[..., FEATURE_NAMES.index("nondecision_rate")].astype(float)
    n = len(behaviour)

    def measurement(replica):
        """One independent measurement of every parameter set's rates."""
        rng = np.random.default_rng([BASE_SEED, index, replica])
        gain = np.exp(rng.uniform(*np.log(nd.GAIN_RANGE), n)) if scenario["gain"] == "unknown" else np.ones(n)
        offset = rng.uniform(*OFFSET_RANGE, n) if scenario["offset"] == "unknown" else None
        measured = nd.measure(rates, nondecision, scenario["n_trials"], scenario["n_neurons"], gain, rng,
                              offset=offset, fano=scenario["fano"])
        return np.concatenate([behaviour.reshape(n, -1), measured[..., selected].reshape(n, -1)], axis=1)

    names = list(c.PARAMETER_NAMES)
    low, high = [c.PRIORS[name][0] for name in names], [c.PRIORS[name][1] for name in names]
    theta = bank["parameters"]
    if scenario["threshold"] == "free":
        names, low, high = names + ["threshold"], low + [nd.THRESHOLD_RANGE[0]], high + [nd.THRESHOLD_RANGE[1]]
        theta = np.column_stack([theta, bank["thresholds"]])
    replicas = [measurement(k) for k in range(scenario["replicas"])]
    return dict(names=names, low=np.array(low), high=np.array(high), prior=theta,
                theta_test=theta[:N_TEST], x_test=replicas[0][:N_TEST],
                theta_train=np.tile(theta[N_TEST:], (len(replicas), 1)),
                x_train=np.concatenate([x[N_TEST:] for x in replicas]))


def fit(job):
    import torch

    from wwparrecdl.inference import fit_posterior, posterior_metrics

    scenario, index = job
    torch.set_num_threads(1)
    start = time.time()
    problem = build(scenario, index)
    posterior = fit_posterior(problem["theta_train"], problem["x_train"], problem["low"], problem["high"],
                              seed=BASE_SEED + index)
    metrics = posterior_metrics(posterior.sample(problem["x_test"], 1000), problem["theta_test"], problem["prior"])
    row = dict(scenario, parts="+".join(map(str, scenario["parts"])),
               n_parameter_sets=len(problem["prior"]) - N_TEST, n_training_rows=len(problem["theta_train"]),
               epochs=posterior.epochs,
               log_posterior_at_truth=float(posterior.log_prob(problem["theta_test"], problem["x_test"]).mean()))
    for parameter in ("jll", "beta"):
        k = problem["names"].index(parameter)
        for key in ("iqr_ratio", "r2", "coverage_50", "coverage_90"):
            row[f"{parameter}_{key}"] = float(metrics[key][k])
    row["minutes"] = (time.time() - start) / 60
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["realism", "budget"])
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2), help="number of processes")
    args = parser.parse_args()
    scenarios = realism_scenarios() if args.stage == "realism" else budget_scenarios()
    offset = 0 if args.stage == "realism" else 100  # keeps the random streams of the two stages apart
    jobs = [(scenario, offset + index) for index, scenario in enumerate(scenarios)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(fit, jobs):
            rows.append(row)
            print({key: (round(value, 3) if isinstance(value, float) else value) for key, value in row.items()
                   if key in ("threshold", "gain", "offset", "fano", "rates", "n_neurons", "n_trials", "parts",
                              "replicas", "jll_iqr_ratio", "minutes")}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(nd.OUT / f"neural_checks_{args.stage}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.drop(columns=["minutes", "jll_r2", "beta_r2", "beta_coverage_90"])
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
