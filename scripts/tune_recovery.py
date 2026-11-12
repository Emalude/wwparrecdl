"""Random search over the recovery network's hyperparameters.

Each trial draws layer widths, learning rate, momentum and batch size, trains on 80% of
the training split and scores the remaining 20%. The test split is never used. The search
space follows the thesis, except that the learning rate is drawn from 1e-5 to 1e-1
instead of 1e-9 to 1e-1.

Example::

    python scripts/tune_recovery.py --data data/free.npz --n-trials 50 --out data/tuning.csv
"""
import argparse
import csv

import numpy as np

from wwparrecdl import constants as c
from wwparrecdl.datasets import load_dataset
from wwparrecdl.recovery import SCALINGS, predict, prepare_data, r2_scores, train_network


def sample_hyperparameters(rng):
    """One draw from the search space."""
    return {
        "hidden": tuple(int(2 ** rng.integers(2, 10)) for _ in range(3)),
        "lr": float(10 ** rng.uniform(-5, -1)),
        "momentum": float(np.exp(rng.uniform(np.log(0.5), np.log(0.9999)))),
        "batch_size": int(rng.choice([25, 50, 75, 100, 125, 150])),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", required=True, help=".npz file written by simulate_dataset.py")
    parser.add_argument("--out", help="CSV file for the results of every trial")
    parser.add_argument("--outputs", nargs="+", choices=c.PARAMETER_NAMES, default=list(c.PARAMETER_NAMES))
    parser.add_argument("--scaling", choices=SCALINGS, default="both")
    parser.add_argument("--n-trials", type=int, default=30, help="number of configurations to try")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    dataset = load_dataset(args.data)
    data = prepare_data(dataset["features"], dataset["parameters"], outputs=args.outputs, scaling=args.scaling)
    n_fit = int(0.8 * len(data.x_train))
    x_fit, y_fit = data.x_train[:n_fit], data.y_train[:n_fit]
    x_val, y_val = data.x_train[n_fit:], data.y_train[n_fit:]

    rng = np.random.default_rng(args.seed)
    rows = []
    for trial in range(args.n_trials):
        params = sample_hyperparameters(rng)
        model = train_network(x_fit, y_fit, epochs=args.epochs, seed=args.seed, **params)
        predictions = predict(model, x_val)
        loss = float(((predictions - y_val) ** 2).mean())
        pearson, _ = r2_scores(predictions, y_val)
        row = {"trial": trial, "validation_loss": loss, "l1": params["hidden"][0], "l2": params["hidden"][1],
               "l3": params["hidden"][2], "lr": params["lr"], "momentum": params["momentum"],
               "batch_size": params["batch_size"]}
        row.update({f"r2_{name}": float(value) for name, value in zip(data.parameter_names, pearson)})
        rows.append(row)
        print(f"trial {trial + 1:3d}/{args.n_trials}  loss {loss:.4f}  hidden {params['hidden']}  "
              f"lr {params['lr']:.2e}  momentum {params['momentum']:.3f}  batch {params['batch_size']}", flush=True)

    finite = [row for row in rows if np.isfinite(row["validation_loss"])]
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not finite:
        raise SystemExit("every trial diverged")
    best = min(finite, key=lambda row: row["validation_loss"])
    print("\nBest configuration:")
    for key, value in best.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
