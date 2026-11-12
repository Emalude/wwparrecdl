"""Does a speed-accuracy manipulation identify jll when the thresholds are unknown?

Each parameter set gets two decision thresholds, drawn independently from 8 to 20 Hz and
ordered: a "speed" condition (the lower one) and an "accuracy" condition. All other
parameters are shared between the conditions. Posteriors are estimated for one condition
(accuracy) or both, with the thresholds either known (given to the estimator as inputs)
or free (inferred with the other parameters).

    python experiments/threshold_design.py simulate     # about 50 minutes on 10 cores
    python experiments/threshold_design.py fit          # about 40 minutes
    python experiments/threshold_design.py figure       # redraw the figure from saved results

``simulate`` writes results/design/bank_thresholds.npz (not committed). ``fit`` writes
results/design/threshold_design.csv, threshold_separation.csv and
results/threshold_design.png.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wwparrecdl import constants as c
from wwparrecdl.datasets import sample_prior, simulate_design_features
from wwparrecdl.features import FEATURE_NAMES

OUT = Path(__file__).resolve().parent / "results" / "design"
BANK = OUT / "bank_thresholds.npz"
BASE_SEED = 20261115
N_DRAWS = 50000
THRESHOLD_RANGE = (8.0, 20.0)
CONDITIONS = ("speed", "accuracy")
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
TRIAL_COUNTS = [125, 250, 500, 1000, 2000]
PILOT_TRIALS = 200
PILOT_MAX_NONDECISION = 0.35
MAX_NONDECISION = 0.2

N_TEST = 1000
N_POSTERIOR_SAMPLES = 1000
MAX_EPOCHS = 400
#: Scenario -> (conditions used, whether their thresholds are inferred).
SCENARIOS = {
    "one condition, threshold known": (("accuracy",), False),
    "one condition, threshold free": (("accuracy",), True),
    "two conditions, thresholds known": (CONDITIONS, False),
    "two conditions, thresholds free": (CONDITIONS, True),
}
#: Coherence sets, as percentages.
COHERENCE_SETS = {"12.8": [12.8], "all six": [0.0, 3.2, 6.4, 12.8, 25.6, 51.2]}


def simulate(workers):
    """Simulate the bank: both conditions of every parameter set that can perform the task."""
    start = time.time()
    parameters = sample_prior(N_DRAWS, np.random.default_rng([BASE_SEED, 0]))
    thresholds = np.sort(np.random.default_rng([BASE_SEED, 1]).uniform(*THRESHOLD_RANGE, (N_DRAWS, 2)), axis=1)
    nondecision = FEATURE_NAMES.index("nondecision_rate")

    # Non-decisions are most frequent at zero coherence under the higher threshold.
    pilot = simulate_design_features(parameters, [0.0], [PILOT_TRIALS], threshold=thresholds[:, 1], workers=workers,
                                     seeds=np.random.SeedSequence([BASE_SEED, 2]).spawn(N_DRAWS))[:, 0, 0, :]
    passed = pilot[:, nondecision] < PILOT_MAX_NONDECISION
    print(f"pilot: {passed.sum()} of {N_DRAWS} parameter sets pass ({(time.time() - start) / 60:.1f} min)", flush=True)

    shape = (N_DRAWS, len(CONDITIONS), len(COHERENCES), len(TRIAL_COUNTS), len(FEATURE_NAMES))
    features = np.full(shape, np.nan, np.float32)
    for k in range(len(CONDITIONS)):
        seeds = np.random.SeedSequence([BASE_SEED, 3, k]).spawn(N_DRAWS)
        features[passed, k] = simulate_design_features(
            parameters[passed], COHERENCES, TRIAL_COUNTS, threshold=thresholds[passed, k], workers=workers,
            seeds=[seed for seed, keep in zip(seeds, passed) if keep])
        print(f"{CONDITIONS[k]} condition done ({(time.time() - start) / 60:.1f} min)", flush=True)
    zero, largest = COHERENCES.index(0.0), len(TRIAL_COUNTS) - 1
    valid = passed & (features[:, :, zero, largest, nondecision] < MAX_NONDECISION).all(axis=1)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BANK, parameters=parameters, thresholds=thresholds, features=features, valid=valid,
                        coherences=np.array(COHERENCES), trial_counts=np.array(TRIAL_COUNTS),
                        conditions=np.array(CONDITIONS), feature_names=np.array(FEATURE_NAMES),
                        parameter_names=np.array(c.PARAMETER_NAMES))
    print(f"wrote {BANK.name}: {valid.sum()} valid parameter sets ({(time.time() - start) / 60:.1f} min)", flush=True)


def scenario_data(scenario, coherence_set, n_trials, parameters, thresholds, features, coherences, trial_counts):
    """Inference problem of one scenario and design: (names, low, high, theta, x)."""
    conditions, free = SCENARIOS[scenario]
    used = [CONDITIONS.index(name) for name in conditions]
    columns = [coherences.index(value) for value in COHERENCE_SETS[coherence_set]]
    level = trial_counts.index(n_trials)
    x = np.concatenate([features[:, k][:, columns, level, :].reshape(len(features), -1) for k in used], axis=1)

    names = list(c.PARAMETER_NAMES)
    low = [c.PRIORS[name][0] for name in names]
    high = [c.PRIORS[name][1] for name in names]
    theta = parameters
    if free:  # the thresholds are inferred
        names += [f"threshold_{name}" for name in conditions]
        low, high = low + [THRESHOLD_RANGE[0]] * len(used), high + [THRESHOLD_RANGE[1]] * len(used)
        theta = np.column_stack([parameters, thresholds[:, used]])
    else:  # the thresholds are known: they are part of the data
        x = np.column_stack([x, thresholds[:, used]])
    return names, np.array(low), np.array(high), theta, x


def fit_scenario(job):
    """Train and evaluate the estimator of one scenario and design.

    Returns the metric rows and, per test set, the posterior interquartile range of jll.
    """
    import torch

    from wwparrecdl.inference import fit_posterior, posterior_correlation, posterior_metrics

    *design, seed = job
    scenario, coherence_set, n_trials = design[:3]
    torch.set_num_threads(1)
    start = time.time()
    names, low, high, theta, x = scenario_data(*design)

    posterior = fit_posterior(theta[N_TEST:], x[N_TEST:], low, high, seed=seed, max_epochs=MAX_EPOCHS)
    samples = posterior.sample(x[:N_TEST], N_POSTERIOR_SAMPLES)
    metrics = posterior_metrics(samples, theta[:N_TEST], theta)
    jll, beta = names.index("jll"), names.index("beta")
    base = dict(scenario=scenario, coherence_set=coherence_set, n_trials=n_trials,
                total_trials=n_trials * len(COHERENCE_SETS[coherence_set]) * len(SCENARIOS[scenario][0]),
                n_train=len(theta) - N_TEST,
                epochs=posterior.epochs,
                jll_beta_correlation=float(np.median(posterior_correlation(samples, jll, beta))),
                minutes=(time.time() - start) / 60)
    rows = [dict(base, parameter=name, **{key: float(value[k]) for key, value in metrics.items()})
            for k, name in enumerate(names)]
    jll_iqr = np.subtract(*np.quantile(samples[:, :, jll], [0.75, 0.25], axis=0))
    return rows, jll_iqr


def separation_table(widths, thresholds, prior_iqr):
    """Posterior width of jll against the difference between the two thresholds."""
    separation = thresholds[:N_TEST, 1] - thresholds[:N_TEST, 0]
    edges = [0.0, 1.0, 2.0, 4.0, 6.0, 12.0]
    rows = []
    for (scenario, coherence_set, n_trials), jll_iqr in widths.items():
        for low, high in zip(edges[:-1], edges[1:]):
            inside = (separation >= low) & (separation < high)
            rows.append(dict(scenario=scenario, coherence_set=coherence_set, n_trials=n_trials,
                             separation_low=low, separation_high=high, n_test=int(inside.sum()),
                             jll_iqr_ratio=float(np.median(jll_iqr[inside]) / prior_iqr)))
    return pd.DataFrame(rows)


def make_figure(df, separation, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.labelcolor": "#52514e", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 5,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True, facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
    style = {
        "one condition, threshold known": dict(color="#2a78d6", marker="o", linestyle="-"),
        "one condition, threshold free": dict(color="#2a78d6", marker="o", linestyle=":", markerfacecolor="none"),
        "two conditions, thresholds known": dict(color="#eb6834", marker="s", linestyle="-"),
        "two conditions, thresholds free": dict(color="#eb6834", marker="s", linestyle=":", markerfacecolor="none"),
    }

    def widths(ax, parameter, coherence_set, title):
        for scenario in SCENARIOS:
            sub = df[(df["scenario"] == scenario) & (df["coherence_set"] == coherence_set)
                     & (df["parameter"] == parameter)].sort_values("n_trials")
            label = scenario.capitalize() + (" (upper bound)" if scenario == "two conditions, thresholds known" else "")
            ax.plot(sub["n_trials"], sub["iqr_ratio"], label=label, **style[scenario])
        ax.set_xscale("log")
        ax.set_xticks(TRIAL_COUNTS, [str(n) for n in TRIAL_COUNTS])
        ax.minorticks_off()
        ax.set_ylim(0, 1.1)
        ax.set(title=title, xlabel="Trials per coherence and condition", ylabel="Posterior IQR / prior IQR")

    widths(axes[0, 0], "jll", "12.8", "(a) Posterior width of Jll, one coherence (12.8%)")
    widths(axes[0, 1], "jll", "all six", "(b) Posterior width of Jll, six coherences")
    widths(axes[1, 0], "beta", "all six", "(c) Posterior width of β, six coherences")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="lower left")

    ax = axes[1, 1]
    sub = separation[(separation["scenario"] == "two conditions, thresholds free")
                     & (separation["coherence_set"] == "all six")]
    labels = [f"{low:g} to {high:g}" for low, high in zip(sub["separation_low"].unique(),
                                                          sub["separation_high"].unique())]
    for n_trials, color in zip((250, 1000, 2000), ("#86b6ef", "#2a78d6", "#184f95")):
        rows = sub[sub["n_trials"] == n_trials]
        ax.plot(range(len(rows)), rows["jll_iqr_ratio"], color=color, marker="o", label=f"{n_trials} trials")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1.1)
    ax.set(title="(d) Jll width by threshold difference, thresholds free",
           xlabel="Accuracy threshold − speed threshold (Hz)", ylabel="Posterior IQR / prior IQR")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())


def fit(workers):
    bank = np.load(BANK)
    valid = bank["valid"]
    parameters, thresholds, features = bank["parameters"][valid], bank["thresholds"][valid], bank["features"][valid]
    coherences = np.round(bank["coherences"] * 100, 1).tolist()
    trial_counts = bank["trial_counts"].tolist()
    print(f"{valid.sum()} of {len(valid)} parameter sets are valid in both conditions; "
          f"{N_TEST} are held out for testing", flush=True)

    designs = [(scenario, name, n) for scenario in SCENARIOS for name in COHERENCE_SETS for n in trial_counts]
    jobs = [(*design, parameters, thresholds, features, coherences, trial_counts, BASE_SEED + 100 + index)
            for index, design in enumerate(designs)]
    rows, jll_widths = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for design, (design_rows, jll_iqr) in zip(designs, pool.map(fit_scenario, jobs)):
            rows += design_rows
            jll_widths[design] = jll_iqr
            print(f"{design[0]:>34s}  {design[1]:>8s}  n={design[2]:4d}  jll width {design_rows[0]['iqr_ratio']:.2f}  "
                  f"({design_rows[0]['minutes']:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "threshold_design.csv", index=False, float_format="%.4f")
    prior_iqr = np.subtract(*np.quantile(parameters[:, c.PARAMETER_NAMES.index("jll")], [0.75, 0.25]))
    two_conditions = {design: width for design, width in jll_widths.items() if design[0].startswith("two")}
    separation = separation_table(two_conditions, thresholds, prior_iqr)
    separation.to_csv(OUT / "threshold_separation.csv", index=False, float_format="%.4f")
    make_figure(df, separation, OUT.parent / "threshold_design.png")

    pd.set_option("display.width", 220, "display.max_rows", 300)
    for parameter in ("jll", "beta", "jlr", "ndt", "threshold_accuracy", "threshold_speed"):
        sub = df[df["parameter"] == parameter]
        print(f"\nPosterior IQR / prior IQR of {parameter}")
        print(sub.pivot(index=["coherence_set", "scenario"], columns="n_trials", values="iqr_ratio")
              .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nR^2 of the posterior mean of jll")
    print(df[df["parameter"] == "jll"].pivot(index=["coherence_set", "scenario"], columns="n_trials", values="r2")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nCoverage of central intervals over all fits (nominal 0.50 and 0.90)")
    print(df.groupby("parameter")[["coverage_50", "coverage_90"]].agg(["mean", "min", "max"])
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nPosterior width of jll by threshold difference (two conditions, six coherences)")
    sub = separation[separation["coherence_set"] == "all six"]
    print(sub.pivot(index=["scenario", "n_trials"], columns="separation_low", values="jll_iqr_ratio")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print(sub[sub["n_trials"] == 2000].groupby("separation_low")["n_test"].first().to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["simulate", "fit", "figure"])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="threads (simulate) or processes (fit)")
    args = parser.parse_args()
    if args.command == "simulate":
        simulate(args.workers)
    elif args.command == "fit":
        fit(max(1, args.workers - 2))
    else:
        make_figure(pd.read_csv(OUT / "threshold_design.csv"), pd.read_csv(OUT / "threshold_separation.csv"),
                    OUT.parent / "threshold_design.png")


if __name__ == "__main__":
    main()
