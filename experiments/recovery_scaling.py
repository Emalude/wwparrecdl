"""Measure how well the network recovers each parameter, and what limits it.

Datasets follow the thesis design: 5,000 parameter sets from the priors, 10,000 trials
each at 15% coherence. Each is trained with three treatments of inputs and targets (no
scaling as in the thesis, z-scored targets, z-scored inputs and targets) and three
training seeds. Comparing the dataset with all four parameters free against those with
Jll or beta held fixed shows how much of the difficulty is the trade-off between the two.

    python experiments/recovery_scaling.py simulate            # about 8 minutes per dataset on 10 cores
    python experiments/recovery_scaling.py train

Simulated datasets are cached in results/recovery/, so ``train`` can be rerun alone.
"""
import argparse
import os
from pathlib import Path

import pandas as pd

from wwparrecdl import constants as c
from wwparrecdl.datasets import generate_dataset, load_dataset, save_dataset

OUT = Path(__file__).resolve().parent / "results" / "recovery"
BASE_SEED = 20261111

#: Dataset name -> (threshold in Hz, parameters held fixed).
DATASETS = {
    "thr15_free": (15.0, {}),
    "thr15_fix_jll": (15.0, {"jll": c.REFERENCE_JLL}),
    "thr15_fix_beta": (15.0, {"beta": c.REFERENCE_BETA}),
    "thr10_free": (10.0, {}),
}
N_SAMPLES, N_TRIALS, COHERENCE = 5000, 10000, 0.15
SCALINGS = ("none", "targets", "both")
TRAINING_SEEDS = (0, 1, 2)


def simulate(name, workers):
    path = OUT / f"{name}.npz"
    if path.exists():
        print(f"{path.name} exists, skipping", flush=True)
        return
    threshold, fixed = DATASETS[name]
    dataset = generate_dataset(N_SAMPLES, N_TRIALS, COHERENCE, seed=[BASE_SEED, list(DATASETS).index(name)],
                               fixed=fixed, threshold=threshold, workers=workers)
    save_dataset(path, dataset)
    print(f"wrote {path.name}", flush=True)


def train_dataset(name):
    """Train the thesis network with each scaling and seed; one row per parameter."""
    from wwparrecdl.recovery import evaluate, prepare_data, train_network

    dataset = load_dataset(OUT / f"{name}.npz")
    outputs = [parameter for parameter in c.PARAMETER_NAMES if parameter not in DATASETS[name][1]]
    rows = []
    for scaling in SCALINGS:
        data = prepare_data(dataset["features"], dataset["parameters"], outputs=outputs, scaling=scaling)
        for seed in TRAINING_SEEDS:
            scores = evaluate(train_network(data.x_train, data.y_train, seed=seed), data)
            rows += [dict(dataset=name, scaling=scaling, seed=seed, n_kept=data.n_kept, parameter=parameter, **score)
                     for parameter, score in scores.items()]
    print(f"trained {name}", flush=True)
    return rows


def train():
    rows = [row for name in DATASETS if (OUT / f"{name}.npz").exists() for row in train_dataset(name)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "recovery_r2.csv", index=False, float_format="%.4f")
    summary = (df.groupby(["dataset", "scaling", "parameter"])
                 .agg(r2=("r2_pearson", "mean"), r2_min=("r2_pearson", "min"), r2_max=("r2_pearson", "max"),
                      r2_det=("r2_determination", "mean"), n_kept=("n_kept", "first"))
                 .reset_index())
    summary.to_csv(OUT / "recovery_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["simulate", "train"])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of threads")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "simulate":
        for name in args.datasets:
            simulate(name, args.workers)
    else:
        train()


if __name__ == "__main__":
    main()
