"""Check that behaviour does not depend on the integration step.

Simulates three parameter sets (the reference point and the two ends of the iso-lambda
ridge) at three coherences with steps of 1, 0.5, 0.25 and 0.1 ms, and reports accuracy
and correct-RT quantiles relative to the finest step.

    python experiments/timestep_convergence.py

Writes results/timestep_convergence.csv.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wwparrecdl import constants as c
from wwparrecdl import simulate_trials
from wwparrecdl import theory as th

RESULTS = Path(__file__).resolve().parent / "results"
BASE_SEED = 20261112
N_TRIALS = 40000
STEPS = [1.0, 0.5, 0.25, 0.1]
COHERENCES = [0.0, 0.128, 0.512]


def points():
    target = th.normal_form(*th.REFERENCE, c.I0)["lambda"]
    return [th.REFERENCE] + [(jll, round(float(th.iso_lambda_beta(jll, c.I0, target)), 4)) for jll in (0.25, 0.30)]


def run(job):
    (index, (jll, beta)), (k, coherence), dt = job
    times, choices = simulate_trials(jll, c.REFERENCE_JLR, beta, coherence, N_TRIALS, dt=dt,
                                     seed=[BASE_SEED, index, k, round(dt * 100)])
    correct, decided = choices == 1, choices != -1
    accuracy = correct.sum() / decided.sum()
    q10, q50, q90 = np.quantile(times[correct], [0.1, 0.5, 0.9])
    return dict(Jll=jll, beta=beta, coherence=coherence, dt=dt, accuracy=accuracy,
                accuracy_se=np.sqrt(accuracy * (1 - accuracy) / decided.sum()),
                nondecision_rate=1 - decided.mean(), rt_q10=q10, rt_q50=q50, rt_q90=q90,
                rt_q50_se=1.2533 * times[correct].std() / np.sqrt(correct.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of threads")
    args = parser.parse_args()
    jobs = [(p, k, dt) for p in enumerate(points()) for k in enumerate(COHERENCES) for dt in STEPS]
    with ThreadPoolExecutor(args.workers) as pool:
        df = pd.DataFrame(list(pool.map(run, jobs)))
    finest = df[df["dt"] == min(STEPS)].set_index(["Jll", "coherence"])
    keys = pd.MultiIndex.from_frame(df[["Jll", "coherence"]])
    df["accuracy_diff"] = df["accuracy"] - finest["accuracy"].reindex(keys).to_numpy()
    for q in ("rt_q10", "rt_q50", "rt_q90"):
        df[f"{q}_rel_diff"] = df[q] / finest[q].reindex(keys).to_numpy() - 1
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "timestep_convergence.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    coarse = df[df["dt"] > min(STEPS)]
    print("\nLargest difference from dt = 0.1 ms, by step")
    print(coarse.assign(acc=coarse["accuracy_diff"].abs(), q10=coarse["rt_q10_rel_diff"].abs(),
                        q50=coarse["rt_q50_rel_diff"].abs(), q90=coarse["rt_q90_rel_diff"].abs())
          .groupby("dt")[["acc", "q10", "q50", "q90"]].max().to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
