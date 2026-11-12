"""Generate a parameter-recovery dataset.

Draws parameter sets from the priors, simulates trials for each and stores the
parameters with their summary features in one ``.npz`` file.

Examples
--------
The thesis design (5,000 parameter sets, 10,000 trials each, 15% coherence)::

    python scripts/simulate_dataset.py --out data/free.npz

The same with beta held at 1::

    python scripts/simulate_dataset.py --out data/fix_beta.npz --fix beta=1.0
"""
import argparse
import os
import time

from wwparrecdl import constants as c
from wwparrecdl.datasets import generate_dataset, save_dataset


def parse_fixed(items):
    fixed = {}
    for item in items:
        name, _, value = item.partition("=")
        if name not in c.PARAMETER_NAMES or not value:
            raise SystemExit(f"--fix expects NAME=VALUE with NAME in {c.PARAMETER_NAMES}, got {item!r}")
        fixed[name] = float(value)
    return fixed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", required=True, help="output .npz file")
    parser.add_argument("--n-samples", type=int, default=5000, help="number of parameter sets")
    parser.add_argument("--n-trials", type=int, default=10000, help="trials per parameter set")
    parser.add_argument("--coherence", type=float, default=0.15, help="motion coherence as a fraction")
    parser.add_argument("--threshold", type=float, default=c.THRESHOLD, help="decision threshold (Hz)")
    parser.add_argument("--i0", type=float, default=c.I0, help="background current (nA)")
    parser.add_argument("--dt", type=float, default=c.DT, help="integration step (ms)")
    parser.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE",
                        help="hold a parameter fixed instead of drawing it; repeatable")
    parser.add_argument("--seed", type=int, default=0, help="master seed")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of threads")
    args = parser.parse_args(argv)

    start = time.time()
    dataset = generate_dataset(args.n_samples, args.n_trials, args.coherence, seed=args.seed,
                               fixed=parse_fixed(args.fix), threshold=args.threshold, i0=args.i0,
                               dt=args.dt, workers=args.workers)
    save_dataset(args.out, dataset)
    print(f"Simulated {args.n_samples} parameter sets x {args.n_trials} trials "
          f"in {(time.time() - start) / 60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
