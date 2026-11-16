"""Do firing rates identify jll where behaviour alone does not?

Trial-averaged firing rates are added to the behavioural summary features: the rate of
each population over the first 100 ms after stimulus onset, and the rates of the winning
and losing populations at the decision. They are measured as spike counts, so they carry
Poisson noise that depends on the number of neurons recorded from each population.

Three questions are asked of the posterior of jll:

* how much the rates help, for 1, 10 or 100 neurons per population;
* whether the help survives an unknown gain between the model's rates and the recorded
  ones (each data set is scaled by a factor between 0.5 and 2 that the estimator is not
  told);
* whether the rates make it unnecessary to know the decision threshold.

    python experiments/neural_design.py simulate     # about 50 minutes on 10 cores
    python experiments/neural_design.py fit          # about 50 minutes
    python experiments/neural_design.py figure       # redraw the figure from saved results

``simulate`` writes results/design/bank_rates_fixed.npz (threshold 15 Hz) and
bank_rates_random.npz (threshold drawn from 8 to 20 Hz); neither is committed. ``fit``
writes results/design/neural_design.csv, neural_anchor.npz and results/neural_design.png.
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
from wwparrecdl.features import FEATURE_NAMES, RATE_FEATURE_NAMES

OUT = Path(__file__).resolve().parent / "results" / "design"
BASE_SEED = 20261117
N_DRAWS = 50000
THRESHOLD_RANGE = (8.0, 20.0)
BANKS = ("fixed", "random")  # threshold fixed at 15 Hz, or drawn at random for each parameter set
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
TRIAL_COUNTS = [125, 500, 2000]
PILOT_TRIALS = 200
PILOT_MAX_NONDECISION = 0.35
MAX_NONDECISION = 0.2

N_TEST = 1000
N_POSTERIOR_SAMPLES = 1000
ANCHOR = np.array([c.REFERENCE_JLL, c.REFERENCE_JLR, 300.0, c.REFERENCE_BETA])
#: Coherence sets, as percentages.
COHERENCE_SETS = {"12.8": [12.8], "all six": [0.0, 3.2, 6.4, 12.8, 25.6, 51.2]}
#: Which firing rates a design includes.
RATE_SETS = {"none": (), "all": RATE_FEATURE_NAMES, "early": RATE_FEATURE_NAMES[:2], "decision": RATE_FEATURE_NAMES[2:]}
#: Window (s) over which each rate is measured in every trial.
WINDOWS = {"early_rate_pop1": 0.1, "early_rate_pop2": 0.1, "winner_rate_at_decision": 0.05,
           "loser_rate_at_decision": 0.05}
GAIN_RANGE = (0.5, 2.0)  # unknown factor between the model's rates and the recorded ones
NEURONS = (1, 10, 100)
#: Designs whose estimators are retrained with fewer simulations and other seeds.
CHECK_BUDGETS = (5000, 10000)
CHECK_SEEDS = (1, 2)


def bank_path(kind, part=0):
    """File of one bank. Parts above 0 are further, independent draws used by neural_checks.py."""
    return OUT / (f"bank_rates_{kind}.npz" if part == 0 else f"bank_rates_{kind}_part{part}.npz")


def simulate(kind, workers, part=0):
    """Simulate one bank: behavioural and firing-rate features of every valid parameter set."""
    start = time.time()
    index = BANKS.index(kind)

    def stream(k):  # entropy of the k-th random stream of this bank and part
        return [BASE_SEED, index, k] if part == 0 else [BASE_SEED, index, k, part]

    parameters = sample_prior(N_DRAWS, np.random.default_rng(stream(0)))
    thresholds = (np.full(N_DRAWS, c.THRESHOLD) if kind == "fixed"
                  else np.random.default_rng(stream(1)).uniform(*THRESHOLD_RANGE, N_DRAWS))
    nondecision = FEATURE_NAMES.index("nondecision_rate")

    pilot = simulate_design_features(parameters, [0.0], [PILOT_TRIALS], threshold=thresholds, workers=workers,
                                     seeds=np.random.SeedSequence(stream(2)).spawn(N_DRAWS))[:, 0, 0, :]
    passed = pilot[:, nondecision] < PILOT_MAX_NONDECISION
    print(f"{kind}: pilot passes {passed.sum()} of {N_DRAWS} parameter sets ({(time.time() - start) / 60:.1f} min)",
          flush=True)

    seeds = np.random.SeedSequence(stream(3)).spawn(N_DRAWS)
    shape = (N_DRAWS, len(COHERENCES), len(TRIAL_COUNTS))
    features = np.full((*shape, len(FEATURE_NAMES)), np.nan, np.float32)
    rates = np.full((*shape, len(RATE_FEATURE_NAMES)), np.nan, np.float32)
    features[passed], rates[passed] = simulate_design_features(
        parameters[passed], COHERENCES, TRIAL_COUNTS, threshold=thresholds[passed], workers=workers, with_rates=True,
        seeds=[seed for seed, keep in zip(seeds, passed) if keep])
    valid = passed & (features[:, COHERENCES.index(0.0), -1, nondecision] < MAX_NONDECISION)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bank_path(kind, part), parameters=parameters, thresholds=thresholds, features=features,
                        rates=rates, valid=valid, coherences=np.array(COHERENCES),
                        trial_counts=np.array(TRIAL_COUNTS), feature_names=np.array(FEATURE_NAMES),
                        rate_feature_names=np.array(RATE_FEATURE_NAMES), parameter_names=np.array(c.PARAMETER_NAMES))
    print(f"wrote {bank_path(kind, part).name}: {valid.sum()} valid parameter sets "
          f"({(time.time() - start) / 60:.1f} min)",
          flush=True)


def designs():
    """Every design fitted, as dictionaries."""
    result = []
    for coherence_set in COHERENCE_SETS:
        for n_trials in TRIAL_COUNTS:
            base = dict(coherence_set=coherence_set, n_trials=n_trials)
            fixed = dict(base, bank="fixed", threshold="known")
            result.append(dict(fixed, rates="none", n_neurons=0, gain="known"))
            for gain in ("known", "unknown"):
                result += [dict(fixed, rates="all", n_neurons=n, gain=gain) for n in NEURONS]
                result += [dict(fixed, rates=rates, n_neurons=10, gain=gain) for rates in ("early", "decision")]
            free = dict(base, bank="random", threshold="free")
            result.append(dict(free, rates="none", n_neurons=0, gain="known"))
            result += [dict(free, rates="all", n_neurons=10, gain=gain) for gain in ("known", "unknown")]
    return result


def measure(rates, nondecision, n_trials, n_neurons, gain, rng, offset=None, fano=1.0):
    """Firing rates as measured from spike counts.

    ``rates`` holds trial-averaged rates with the last axis ordered as
    RATE_FEATURE_NAMES. Each of ``n_neurons`` neurons per population fires at ``gain``
    times the model's rate plus ``offset`` (Hz; one value per parameter set), and spikes
    are counted in a fixed window per trial. Counts are Poisson, or overdispersed with
    variance ``fano`` times the mean when ``fano`` exceeds 1. Rates at the decision use
    decided trials only.
    """
    window = np.array([WINDOWS[name] for name in RATE_FEATURE_NAMES])
    trials = np.stack([np.full_like(nondecision, n_trials)] * 2
                      + [np.maximum(np.round(n_trials * (1 - nondecision)), 1)] * 2, axis=-1)
    exposure = window * trials * n_neurons
    per_set = (-1, *[1] * (rates.ndim - 1))
    recorded = gain.reshape(per_set) * rates + (0.0 if offset is None else offset.reshape(per_set))
    expected = np.clip(recorded, 0, None) * exposure
    if fano > 1:  # gamma-Poisson mixture: mean ``expected``, variance ``fano * expected``
        expected = rng.gamma(np.maximum(expected, 1e-12) / (fano - 1), fano - 1)
    return rng.poisson(expected) / exposure


def design_problem(design, bank, index, anchor=None):
    """Inference problem of one design: (names, low, high, theta, x, x_anchor)."""
    columns = [bank["coherences"].index(value) for value in COHERENCE_SETS[design["coherence_set"]]]
    level = bank["trial_counts"].index(design["n_trials"])
    selected = [RATE_FEATURE_NAMES.index(name) for name in RATE_SETS[design["rates"]]]
    nondecision_column = FEATURE_NAMES.index("nondecision_rate")

    def inputs(features, rates, gain, rng):
        behaviour = features[:, columns, level, :]
        parts = [behaviour.reshape(len(features), -1)]
        if selected:
            measured = measure(rates[:, columns, level, :].astype(float),
                               behaviour[..., nondecision_column].astype(float), design["n_trials"],
                               design["n_neurons"], gain, rng)
            parts.append(measured[..., selected].reshape(len(features), -1))
        return np.concatenate(parts, axis=1)

    rng = np.random.default_rng([BASE_SEED, 10, index])
    n = len(bank["parameters"])
    gain = (np.exp(rng.uniform(*np.log(GAIN_RANGE), n)) if design["gain"] == "unknown" else np.ones(n))
    x = inputs(bank["features"], bank["rates"], gain, rng)
    names = list(c.PARAMETER_NAMES)
    low, high = [c.PRIORS[name][0] for name in names], [c.PRIORS[name][1] for name in names]
    theta = bank["parameters"]
    if design["threshold"] == "free":
        names, low, high = names + ["threshold"], low + [THRESHOLD_RANGE[0]], high + [THRESHOLD_RANGE[1]]
        theta = np.column_stack([theta, bank["thresholds"]])
    x_anchor = None
    if anchor is not None and design["bank"] == "fixed":  # the anchor experiment has a gain of 1
        x_anchor = inputs(*anchor, np.ones(1), np.random.default_rng([BASE_SEED, 11, index]))
    return names, np.array(low), np.array(high), theta, x, x_anchor


def fit_design(job):
    """Train and evaluate one estimator; returns (metric rows, anchor samples or None)."""
    import torch

    from wwparrecdl.inference import fit_posterior, posterior_correlation, posterior_metrics

    design, (names, low, high, theta, x, x_anchor), budget, seed = job
    torch.set_num_threads(1)
    start = time.time()
    stop = len(theta) if budget is None else N_TEST + budget
    posterior = fit_posterior(theta[N_TEST:stop], x[N_TEST:stop], low, high, seed=seed)
    samples = posterior.sample(x[:N_TEST], N_POSTERIOR_SAMPLES)
    metrics = posterior_metrics(samples, theta[:N_TEST], theta)
    jll, beta = names.index("jll"), names.index("beta")
    base = dict(design, n_simulations=stop - N_TEST, seed=seed, epochs=posterior.epochs,
                log_posterior_at_truth=float(posterior.log_prob(theta[:N_TEST], x[:N_TEST]).mean()),
                jll_beta_correlation=float(np.median(posterior_correlation(samples, jll, beta))),
                minutes=(time.time() - start) / 60)
    rows = [dict(base, parameter=name, **{key: float(value[k]) for key, value in metrics.items()})
            for k, name in enumerate(names)]
    anchor_samples = None if x_anchor is None else posterior.sample(x_anchor, 4000)[:, 0, :]
    return rows, anchor_samples


def load_bank(kind, parts=(0,)):
    """Valid parameter sets of one bank, with the given parts concatenated."""
    arrays = {key: [] for key in ("parameters", "thresholds", "features", "rates")}
    for part in parts:
        data = np.load(bank_path(kind, part))
        valid = data["valid"]
        for key, values in arrays.items():
            values.append(data[key][valid])
    bank = {key: np.concatenate(values) for key, values in arrays.items()}
    bank["coherences"] = np.round(data["coherences"] * 100, 1).tolist()
    bank["trial_counts"] = data["trial_counts"].tolist()
    return bank


def label(design):
    if design["rates"] == "none":
        return "behaviour only"
    return f"{design['rates']} rates, {design['n_neurons']} neurons, gain {design['gain']}"


def anchor_key(design):
    return f"{design['coherence_set']}|{design['n_trials']}|{label(design)}"


def fit(workers):
    banks = {kind: load_bank(kind) for kind in BANKS}
    for kind, bank in banks.items():
        print(f"{kind} threshold: {len(bank['parameters'])} valid parameter sets", flush=True)
    anchor = simulate_design_features(ANCHOR[None], COHERENCES, TRIAL_COUNTS, with_rates=True,
                                      seeds=np.random.SeedSequence([BASE_SEED, 12]).spawn(1))
    all_designs = designs()
    problems = [design_problem(design, banks[design["bank"]], index, anchor)
                for index, design in enumerate(all_designs)]
    jobs = [(design, problem, None, 0) for design, problem in zip(all_designs, problems)]
    # Convergence checks: the largest designs with rates from ten neurons
    for design, problem in zip(all_designs, problems):
        key = (design["coherence_set"], design["n_trials"], design["rates"], design["n_neurons"])
        if key == ("all six", 2000, "all", 10):
            unanchored = (*problem[:5], None)
            jobs += [(design, unanchored, budget, 0) for budget in CHECK_BUDGETS]
            jobs += [(design, unanchored, None, seed) for seed in CHECK_SEEDS]

    rows, anchors = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for (design, _, budget, seed), (design_rows, anchor_samples) in zip(jobs, pool.map(fit_design, jobs)):
            rows += design_rows
            if anchor_samples is not None and (design["coherence_set"], design["n_trials"]) == ("all six", 2000):
                anchors[anchor_key(design)] = anchor_samples
            first = design_rows[0]
            print(f"{design['bank']:>6s} {design['coherence_set']:>8s} n={design['n_trials']:4d} {label(design):>40s} "
                  f"sims={first['n_simulations']:5d} seed={seed}  jll width {first['iqr_ratio']:.2f}  "
                  f"({first['minutes']:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "neural_design.csv", index=False, float_format="%.4f")
    np.savez_compressed(OUT / "neural_anchor.npz", anchor=ANCHOR, **anchors)
    make_figure(df, anchors, OUT.parent / "neural_design.png")
    report(df)


def main_fits(df):
    """Rows of the fits with every simulation and the first seed (not the convergence checks)."""
    full = df.groupby(["bank", "threshold"])["n_simulations"].transform("max")
    return df[(df["n_simulations"] == full) & (df["seed"] == 0)]


def report(df):
    pd.set_option("display.width", 220, "display.max_rows", 300)
    main = main_fits(df).assign(design=lambda d: [label(row) for _, row in d.iterrows()])
    for parameter in ("jll", "beta", "jlr", "ndt", "threshold"):
        sub = main[main["parameter"] == parameter]
        print(f"\nPosterior IQR / prior IQR of {parameter}")
        print(sub.pivot(index=["threshold", "coherence_set", "design"], columns="n_trials", values="iqr_ratio")
              .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nR^2 of the posterior mean of jll")
    print(main[main["parameter"] == "jll"].pivot(index=["threshold", "coherence_set", "design"], columns="n_trials",
                                                 values="r2").to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nCoverage of central intervals over the main fits (nominal 0.50 and 0.90)")
    print(main.groupby("parameter")[["coverage_50", "coverage_90"]].agg(["mean", "min", "max"])
          .to_string(float_format=lambda v: f"{v:.3f}"))
    checks = df[(df["coherence_set"] == "all six") & (df["n_trials"] == 2000) & (df["rates"] == "all")
                & (df["n_neurons"] == 10) & (df["parameter"] == "jll")]
    print("\nConvergence checks (six coherences, 2,000 trials, all rates, 10 neurons): width of jll")
    print(checks[["threshold", "gain", "n_simulations", "seed", "iqr_ratio", "log_posterior_at_truth", "coverage_50"]]
          .sort_values(["threshold", "gain", "n_simulations", "seed"]).to_string(index=False,
                                                                              float_format=lambda v: f"{v:.3f}"))


def make_figure(df, anchors, path):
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
    main = main_fits(df)
    six = main[(main["coherence_set"] == "all six") & (main["threshold"] == "known") & (main["parameter"] == "jll")]

    def line(ax, selection, **style):
        sub = six
        for key, value in selection.items():
            sub = sub[sub[key] == value]
        sub = sub.sort_values("n_trials")
        ax.plot(sub["n_trials"], sub["iqr_ratio"], **style)

    def finish(ax, title):
        ax.set_xscale("log")
        ax.set_xticks(TRIAL_COUNTS, [str(n) for n in TRIAL_COUNTS])
        ax.minorticks_off()
        ax.set_ylim(0, 1.1)
        ax.set(title=title, xlabel="Trials per coherence", ylabel="Posterior IQR / prior IQR of Jll")

    blues = dict(zip(NEURONS, ("#86b6ef", "#2a78d6", "#184f95")))
    for ax, gain, title in ((axes[0, 0], "known", "(a) Behaviour and firing rates, gain known"),
                            (axes[0, 1], "unknown", "(b) Behaviour and firing rates, gain unknown")):
        line(ax, dict(rates="none"), color="#52514e", marker="o", linestyle="--", label="Behaviour only")
        for n in NEURONS:
            line(ax, dict(rates="all", n_neurons=n, gain=gain), color=blues[n], marker="s",
                 label=f"With rates, {n} neuron{'s' if n > 1 else ''} per population")
        finish(ax, title)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.62))

    ax = axes[1, 0]
    line(ax, dict(rates="none"), color="#52514e", marker="o", linestyle="--", label="Behaviour only")
    for rates, color, text in (("early", "#1baf7a", "Early rates only"),
                               ("decision", "#eb6834", "Rates at decision only"), ("all", "#2a78d6", "Both")):
        line(ax, dict(rates=rates, n_neurons=10, gain="known"), color=color, marker="s", label=text)
        line(ax, dict(rates=rates, n_neurons=10, gain="unknown"), color=color, marker="s", linestyle=":",
             markerfacecolor="none")
    finish(ax, "(c) Which rates matter (10 neurons; dotted: gain unknown)")
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)

    ax = axes[1, 1]
    jll, beta = c.PARAMETER_NAMES.index("jll"), c.PARAMETER_NAMES.index("beta")
    shown = (("behaviour only", "#52514e", "Behaviour only"),
             ("all rates, 10 neurons, gain unknown", "#eb6834", "With rates (10 neurons), gain unknown"),
             ("all rates, 10 neurons, gain known", "#2a78d6", "With rates (10 neurons), gain known"))
    for name, color, text in shown:
        samples = anchors.get(f"all six|2000|{name}")
        if samples is None:
            continue
        ax.plot(samples[::4, jll], samples[::4, beta], linestyle="none", marker=".", markersize=3, alpha=0.35,
                color=color)
        ax.plot([], [], linestyle="none", marker="o", markersize=5, color=color, label=text)
    ridge_path = OUT.parent / "theory_ridge.csv"
    if ridge_path.exists():
        ridge = pd.read_csv(ridge_path)
        ridge = ridge[ridge["threshold"] == 15.0]
        ax.plot(ridge["Jll"], ridge["beta_simulated"], color="#0b0b0b", linewidth=1.5, label="Calibrated ridge")
    ax.plot(ANCHOR[jll], ANCHOR[beta], marker="*", markersize=14, color="#0b0b0b", markerfacecolor="#fcfcfb",
            linestyle="none", label="True value")
    ax.set_xlim(*c.PRIORS["jll"])
    ax.set(title="(d) Posterior at the anchor, 2,000 trials per coherence", xlabel="Jll", ylabel="β")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["simulate", "fit", "figure"])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="threads (simulate) or processes (fit)")
    parser.add_argument("--part", type=int, default=0, help="simulate a further, independent part of each bank")
    args = parser.parse_args()
    if args.command == "simulate":
        for kind in BANKS:
            simulate(kind, args.workers, args.part)
    elif args.command == "fit":
        fit(max(1, args.workers - 2))
    else:
        df = pd.read_csv(OUT / "neural_design.csv")
        with np.load(OUT / "neural_anchor.npz") as saved:
            anchors = {key: saved[key] for key in saved.files if key != "anchor"}
        make_figure(df, anchors, OUT.parent / "neural_design.png")
        report(df)


if __name__ == "__main__":
    main()
