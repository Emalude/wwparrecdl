"""Train the recovery network on a dataset and report how well each parameter is recovered.

Example::

    python scripts/train_recovery.py --data data/free.npz --out-dir data/models/free

Prints the test-set R^2 of each parameter and, with ``--out-dir``, writes ``metrics.json``
and the network weights (``model.pt``).
"""
import argparse
import json
from pathlib import Path

import torch

from wwparrecdl import constants as c
from wwparrecdl.datasets import load_dataset
from wwparrecdl.recovery import SCALINGS, THESIS_HYPERPARAMETERS, evaluate, prepare_data, train_network


def free_parameters(dataset):
    """Parameters that were drawn, not fixed, when the dataset was generated."""
    fixed = {str(item).split("=")[0] for item in dataset.get("fixed", [])}
    return [name for name in c.PARAMETER_NAMES if name not in fixed]


def main(argv=None):
    h = THESIS_HYPERPARAMETERS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", required=True, help=".npz file written by simulate_dataset.py")
    parser.add_argument("--out-dir", help="directory for metrics.json and model.pt")
    parser.add_argument("--outputs", nargs="+", choices=c.PARAMETER_NAMES,
                        help="parameters to recover (default: those not fixed in the dataset)")
    parser.add_argument("--scaling", choices=SCALINGS, default="both",
                        help="z-score inputs and targets, targets only, or nothing (thesis)")
    parser.add_argument("--hidden", type=int, nargs=3, default=h["hidden"], help="hidden layer widths")
    parser.add_argument("--lr", type=float, default=h["lr"], help="RMSprop learning rate")
    parser.add_argument("--momentum", type=float, default=h["momentum"], help="RMSprop momentum")
    parser.add_argument("--batch-size", type=int, default=h["batch_size"])
    parser.add_argument("--epochs", type=int, default=h["epochs"])
    parser.add_argument("--seed", type=int, default=0, help="seed for initialisation and batch order")
    parser.add_argument("--quiet", action="store_true", help="do not print the loss of each epoch")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.data)
    outputs = args.outputs or free_parameters(dataset)
    data = prepare_data(dataset["features"], dataset["parameters"], outputs=outputs, scaling=args.scaling)
    print(f"{data.n_kept} of {len(dataset['features'])} samples kept; "
          f"{len(data.x_train)} for training, {len(data.x_test)} for testing")
    model = train_network(data.x_train, data.y_train, hidden=tuple(args.hidden), lr=args.lr,
                          momentum=args.momentum, batch_size=args.batch_size, epochs=args.epochs,
                          seed=args.seed, verbose=not args.quiet)
    scores = evaluate(model, data)

    print(f"\n{'parameter':10s} {'R2 (Pearson)':>13s} {'R2 (determination)':>19s}")
    for name, score in scores.items():
        print(f"{name:10s} {score['r2_pearson']:13.3f} {score['r2_determination']:19.3f}")

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        settings = {key: value for key, value in vars(args).items() if key != "quiet"}
        (out_dir / "metrics.json").write_text(json.dumps(
            {"settings": settings, "n_kept": data.n_kept, "n_train": len(data.x_train),
             "n_test": len(data.x_test), "scores": scores}, indent=2))
        torch.save({"state_dict": model.state_dict(), "parameter_names": data.parameter_names,
                    "feature_names": data.feature_names, "hidden": tuple(args.hidden),
                    "y_mean": data.y_mean, "y_sd": data.y_sd}, out_dir / "model.pt")
        print(f"\nWrote {out_dir / 'metrics.json'} and {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
