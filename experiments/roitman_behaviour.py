"""Posterior of the model's parameters given the behaviour of the monkeys of Roitman & Shadlen (2002).

Tests on real data the claim that behaviour alone does not identify jll. For each monkey:

* a bank of parameter sets is simulated with the monkey's own number of trials at each
  coherence, with the decision threshold at 15 Hz;
* a posterior estimator is trained on it (three seeds) and applied to the monkey's
  choices and reaction times;
* a posterior predictive check compares data simulated from the posterior with the
  monkey's.

The data are the reaction-time trials redistributed with PyDDM (Shinn et al., 2020), a
file of 6,149 trials from both monkeys. It is downloaded to data/roitman/, which is not
committed. Reaction times below 100 ms are excluded as anticipations.

A second analysis does not rely on the estimator, which can be unreliable when the model
does not fit the data. ``diagnose`` finds the simulated data sets closest to each
monkey's, under four variants of the model, and reports how well the best ones fit and
which parameters they have:

* the thesis priors (non-decision time 100 to 500 ms, threshold 15 Hz);
* the non-decision time free from 0;
* the same with the noise amplitude multiplied by sqrt(2);
* the same with the threshold free between 6 and 20 Hz.

    python experiments/roitman_behaviour.py simulate     # about 30 minutes on 10 cores
    python experiments/roitman_behaviour.py fit          # about 10 minutes
    python experiments/roitman_behaviour.py diagnose     # about 25 minutes
    python experiments/roitman_behaviour.py figure       # redraw the figure from saved results

Writes results/roitman/posterior_summary.csv, predictive_check.csv, posterior_samples.npz,
closest_sets.csv, closest_fit.csv and results/roitman_behaviour.png.
"""
import argparse
import hashlib
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wwparrecdl import constants as c
from wwparrecdl import simulate_trials
from wwparrecdl import theory as th
from wwparrecdl.datasets import sample_prior
from wwparrecdl.features import FEATURE_NAMES, summary_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "roitman"
OUT = Path(__file__).resolve().parent / "results" / "roitman"
#: The file as of commit 7ce3c8a of the PyDDM repository (MIT licence).
URL = "https://raw.githubusercontent.com/mwshinn/PyDDM/7ce3c8af861913ed17f5d83f5830c4dffd56be9d/doc/downloads/roitman_rts.csv"
SHA256 = "7ac2daa16e9631aa189ae146a89f9f29cc6fccd6c0f31b4d5849990a6cebbd4b"
BASE_SEED = 20261119
MONKEYS = (1, 2)
MIN_RT = 0.1  # s
N_DRAWS = 50000
PILOT_TRIALS = 200
PILOT_MAX_NONDECISION = 0.35
MAX_NONDECISION = 0.2
N_TEST = 1000
FIT_SEEDS = (0, 1, 2)
N_POSTERIOR_SAMPLES = 4000
N_PREDICTIVE = 300
NONDECISION = FEATURE_NAMES.index("nondecision_rate")

#: Features compared in ``diagnose``: accuracy and the reaction times of correct choices.
DISTANCE_FEATURES = ("accuracy", "mean_rt_correct", "rt_q10_correct", "rt_q30_correct", "rt_q50_correct",
                     "rt_q70_correct", "rt_q90_correct")
N_VARIANT_DRAWS = 20000
CLOSEST_FRACTION = 0.01
#: Variant -> (noise factor, threshold range in Hz or None for 15 Hz).
VARIANTS = {
    "ndt free": (1.0, None),
    "ndt free, noise x sqrt(2)": (float(np.sqrt(2.0)), None),
    "ndt free, threshold free": (1.0, (6.0, 20.0)),
}


def load_data():
    """The monkeys' trials, downloaded on first use and checked against a known checksum."""
    path = DATA / "roitman_rts.csv"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(f"{path} does not match the expected checksum")
    data = pd.read_csv(path)
    return data[data["rt"] >= MIN_RT]


def design(data, monkey):
    """Coherences and number of trials at each, for one monkey."""
    counts = data[data["monkey"] == monkey].groupby("coh").size()
    return counts.index.to_numpy(), counts.to_numpy()


def observed_features(data, monkey):
    """Summary features of one monkey's trials, one row per coherence."""
    rows = []
    for coherence in design(data, monkey)[0]:
        trials = data[(data["monkey"] == monkey) & (data["coh"] == coherence)]
        rows.append(summary_features(1000 * trials["rt"].to_numpy(), trials["correct"].to_numpy().astype(int)))
    return np.array(rows)


def simulate_features(parameters, coherences, counts, seeds, workers):
    """Features of each parameter set under a design: array (n_sets, n_coherences, 14)."""
    def one_set(job):
        (jll, jlr, ndt, beta), seed = job
        return [summary_features(*simulate_trials(jll, jlr, beta, coherence, int(n), ndt=ndt, seed=child))
                for coherence, n, child in zip(coherences, counts, seed.spawn(len(coherences)))]

    with ThreadPoolExecutor(workers) as pool:
        return np.array(list(pool.map(one_set, zip(parameters, seeds))), dtype=np.float32)


def bank_path(monkey):
    return DATA / f"bank_monkey{monkey}.npz"


def simulate(workers):
    data = load_data()
    for monkey in MONKEYS:
        start = time.time()
        coherences, counts = design(data, monkey)
        parameters = sample_prior(N_DRAWS, np.random.default_rng([BASE_SEED, monkey, 0]))
        pilot = simulate_features(parameters, [0.0], [PILOT_TRIALS],
                                  np.random.SeedSequence([BASE_SEED, monkey, 1]).spawn(N_DRAWS), workers)
        passed = pilot[:, 0, NONDECISION] < PILOT_MAX_NONDECISION
        seeds = np.random.SeedSequence([BASE_SEED, monkey, 2]).spawn(N_DRAWS)
        features = np.full((N_DRAWS, len(coherences), len(FEATURE_NAMES)), np.nan, np.float32)
        features[passed] = simulate_features(parameters[passed], coherences, counts,
                                             [seed for seed, keep in zip(seeds, passed) if keep], workers)
        valid = passed & (features[:, list(coherences).index(0.0), NONDECISION] < MAX_NONDECISION)
        np.savez_compressed(bank_path(monkey), parameters=parameters, features=features, valid=valid,
                            coherences=coherences, counts=counts)
        print(f"monkey {monkey}: {counts.sum()} trials, {valid.sum()} valid parameter sets "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)


def fit_one(job):
    """Train one estimator; returns posterior samples for the monkey and calibration on held-out sets."""
    import torch

    from wwparrecdl.inference import fit_posterior, posterior_metrics

    monkey, seed, theta, x, x_observed = job
    torch.set_num_threads(1)
    low = np.array([c.PRIORS[name][0] for name in c.PARAMETER_NAMES])
    high = np.array([c.PRIORS[name][1] for name in c.PARAMETER_NAMES])
    posterior = fit_posterior(theta[N_TEST:], x[N_TEST:], low, high, seed=BASE_SEED + 10 * monkey + seed)
    metrics = posterior_metrics(posterior.sample(x[:N_TEST], 1000), theta[:N_TEST], theta)
    return monkey, seed, posterior.sample(x_observed, N_POSTERIOR_SAMPLES)[:, 0, :], metrics


def iqr(values, axis=0):
    return np.subtract(*np.quantile(values, [0.75, 0.25], axis=axis))


def fit(workers):
    data = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    banks, observed, jobs = {}, {}, []
    for monkey in MONKEYS:
        bank = np.load(bank_path(monkey))
        valid = bank["valid"]
        theta, features = bank["parameters"][valid], bank["features"][valid]
        banks[monkey] = (theta, bank["coherences"], bank["counts"])
        observed[monkey] = observed_features(data, monkey)
        jobs += [(monkey, seed, theta, features.reshape(len(theta), -1), observed[monkey].reshape(1, -1))
                 for seed in FIT_SEEDS]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        results = list(pool.map(fit_one, jobs))

    jll, beta = c.PARAMETER_NAMES.index("jll"), c.PARAMETER_NAMES.index("beta")
    rows, samples = [], {}
    for monkey, seed, draws, metrics in results:
        samples[f"monkey{monkey}_seed{seed}"] = draws
        prior = banks[monkey][0]
        quartiles = np.quantile(draws, [0.25, 0.5, 0.75], axis=0)
        for k, name in enumerate(c.PARAMETER_NAMES):
            rows.append(dict(monkey=monkey, seed=seed, parameter=name, median=quartiles[1, k],
                             q25=quartiles[0, k], q75=quartiles[2, k], iqr_ratio=iqr(draws[:, k]) / iqr(prior[:, k]),
                             jll_beta_correlation=np.corrcoef(draws[:, jll], draws[:, beta])[0, 1],
                             test_iqr_ratio=metrics["iqr_ratio"][k], test_coverage_50=metrics["coverage_50"][k],
                             test_coverage_90=metrics["coverage_90"][k]))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "posterior_summary.csv", index=False, float_format="%.5f")
    np.savez_compressed(OUT / "posterior_samples.npz", **samples)

    # Posterior predictive check with the first seed's posterior
    checks = []
    for monkey in MONKEYS:
        _, coherences, counts = banks[monkey]
        rng = np.random.default_rng([BASE_SEED, monkey, 3])
        draws = samples[f"monkey{monkey}_seed{FIT_SEEDS[0]}"]
        draws = draws[rng.choice(len(draws), N_PREDICTIVE, replace=False)]
        simulated = simulate_features(draws, coherences, counts,
                                      np.random.SeedSequence([BASE_SEED, monkey, 4]).spawn(N_PREDICTIVE), workers)
        for i, coherence in enumerate(coherences):
            for k, name in enumerate(FEATURE_NAMES):
                values = simulated[:, i, k].astype(float)
                values = values[values != -1]
                value = observed[monkey][i, k]
                if value == -1 or len(values) < N_PREDICTIVE / 2 or name == "nondecision_rate":
                    continue
                low, median, high = np.quantile(values, [0.025, 0.5, 0.975])
                checks.append(dict(monkey=monkey, coherence=coherence, feature=name, observed=value,
                                   predicted_median=median, predicted_low=low, predicted_high=high,
                                   inside=bool(low <= value <= high)))
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / "predictive_check.csv", index=False, float_format="%.5f")
    make_figure(summary, samples, checks)
    report(summary, checks)


def report(summary, checks):
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print("Posterior for each monkey (median over seeds of each quantity)")
    table = summary.groupby(["monkey", "parameter"])[["median", "q25", "q75", "iqr_ratio"]].median()
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nWidth of the posterior relative to the prior, by seed")
    print(summary.pivot(index=["monkey", "parameter"], columns="seed", values="iqr_ratio")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nCorrelation between jll and beta in the posterior, by seed")
    print(summary[summary["parameter"] == "jll"].pivot(index="monkey", columns="seed", values="jll_beta_correlation")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nCalibration of the estimators on held-out simulations (coverage of 50% and 90% intervals)")
    print(summary.groupby("parameter")[["test_coverage_50", "test_coverage_90"]].agg(["min", "max"])
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nPosterior predictive check: observed features inside the 95% predictive interval")
    print(checks.groupby("monkey")["inside"].agg(["sum", "size", "mean"]).to_string(float_format=lambda v: f"{v:.2f}"))
    scale = checks["feature"].map(lambda name: 1.0 if name == "accuracy" else 3000.0)
    misses = checks[~checks["inside"]].assign(observed=lambda d: d["observed"] * scale[d.index],
                                              predicted_low=lambda d: d["predicted_low"] * scale[d.index],
                                              predicted_high=lambda d: d["predicted_high"] * scale[d.index])
    print("\nFeatures outside it (reaction times in ms)")
    print(misses[["monkey", "coherence", "feature", "observed", "predicted_low", "predicted_high"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def variant_bank(monkey, name, coherences, counts, workers):
    """Simulate a model variant with a non-decision time of 0: (parameters, thresholds, features)."""
    noise_factor, threshold_range = VARIANTS[name]
    index = list(VARIANTS).index(name)
    parameters = sample_prior(N_VARIANT_DRAWS, np.random.default_rng([BASE_SEED, monkey, 20, index]))
    thresholds = (np.full(N_VARIANT_DRAWS, c.THRESHOLD) if threshold_range is None else
                  np.random.default_rng([BASE_SEED, monkey, 21, index]).uniform(*threshold_range, N_VARIANT_DRAWS))
    sigma = noise_factor * c.I0 / c.NOISE_RATIO

    def one_set(job):
        (jll, jlr, _, beta), threshold, seed = job
        settings = dict(threshold=threshold, sigma_noise=sigma)
        pilot = simulate_trials(jll, jlr, beta, 0.0, PILOT_TRIALS, seed=seed, **settings)[1]
        if (pilot == -1).mean() >= PILOT_MAX_NONDECISION:
            return None
        return [summary_features(*simulate_trials(jll, jlr, beta, coherence, int(n), seed=child, **settings))
                for coherence, n, child in zip(coherences, counts, seed.spawn(len(coherences)))]

    seeds = np.random.SeedSequence([BASE_SEED, monkey, 22, index]).spawn(N_VARIANT_DRAWS)
    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(one_set, zip(parameters, thresholds, seeds)))
    kept = np.array([features is not None for features in out])
    features = np.array([features for features in out if features is not None], dtype=float)
    valid = features[:, list(coherences).index(0.0), NONDECISION] < MAX_NONDECISION
    return parameters[kept][valid], thresholds[kept][valid], features[valid]


def closest_sets(parameters, thresholds, features, observed, scale, free_ndt):
    """Distance of every simulated data set to the observed one, and the closest fraction.

    The distance is the root mean square difference of DISTANCE_FEATURES over coherences,
    each divided by ``scale`` (its spread over the main bank). Accuracy at zero coherence
    is left out. With ``free_ndt`` the simulations have no non-decision time and, for each
    set, the non-decision time between 0 and 500 ms that minimises the distance is used.
    """
    columns = [FEATURE_NAMES.index(name) for name in DISTANCE_FEATURES]
    simulated, target = features[:, :, columns], observed[:, columns]
    weight = np.ones_like(scale)
    weight[0, 0] = 0.0
    is_rt = np.array([name != "accuracy" for name in DISTANCE_FEATURES])
    residual = (target[None] - simulated) / scale[None]
    ndt = parameters[:, c.PARAMETER_NAMES.index("ndt")].copy()
    predicted = simulated.copy()
    if free_ndt:  # one ms of non-decision time shifts every RT feature by 1 / RT_SCALE
        per_ms = (1 / 3000) / scale
        slope = (residual[:, :, is_rt] * per_ms[None][:, :, is_rt] * weight[:, is_rt]).sum((1, 2))
        ndt = np.clip(slope / ((per_ms[:, is_rt] ** 2) * weight[:, is_rt]).sum(), 0, 500)
        residual[:, :, is_rt] -= ndt[:, None, None] * per_ms[None][:, :, is_rt]
        predicted[:, :, is_rt] += ndt[:, None, None] / 3000
    distance = np.sqrt(((residual ** 2) * weight).sum((1, 2)) / weight.sum())
    order = np.argsort(distance)
    return distance, order[:max(50, int(CLOSEST_FRACTION * len(order)))], order[0], ndt, predicted


def diagnose(workers):
    data = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    columns = [FEATURE_NAMES.index(name) for name in DISTANCE_FEATURES]
    jll, jlr, beta = (c.PARAMETER_NAMES.index(name) for name in ("jll", "jlr", "beta"))
    rows, fits = [], []
    for monkey in MONKEYS:
        bank = np.load(bank_path(monkey))
        valid = bank["valid"]
        coherences, counts = bank["coherences"], bank["counts"]
        main_parameters, main_features = bank["parameters"][valid], bank["features"][valid].astype(float)
        observed = observed_features(data, monkey)
        scale = main_features[:, :, columns].std(0)
        scale[scale < 1e-6] = 1.0
        cases = [("thesis priors", main_parameters, np.full(len(main_parameters), c.THRESHOLD), main_features, False)]
        cases += [(name, *variant_bank(monkey, name, coherences, counts, workers), True) for name in VARIANTS]
        for name, parameters, thresholds, features, free_ndt in cases:
            distance, close, best, ndt, predicted = closest_sets(parameters, thresholds, features, observed, scale,
                                                                 free_ndt)
            prior_iqr = iqr(main_parameters, axis=0)
            row = dict(monkey=monkey, variant=name, n_sets=len(parameters), n_closest=len(close),
                       best_distance=distance[best], closest_distance=distance[close[-1]],
                       median_distance=np.median(distance),
                       jll_iqr_ratio=iqr(parameters[close, jll]) / prior_iqr[jll],
                       beta_iqr_ratio=iqr(parameters[close, beta]) / prior_iqr[beta],
                       jll_beta_correlation=np.corrcoef(parameters[close, jll], parameters[close, beta])[0, 1])
            for label, values in (("jll", parameters[:, jll]), ("jlr", parameters[:, jlr]),
                                  ("beta", parameters[:, beta]), ("ndt", ndt), ("threshold", thresholds)):
                row[f"{label}_best"] = values[best]
                row[f"{label}_q25"], row[f"{label}_median"], row[f"{label}_q75"] = np.quantile(values[close],
                                                                                              [0.25, 0.5, 0.75])
            rows.append(row)
            for i, coherence in enumerate(coherences):
                fits.append(dict(monkey=monkey, variant=name, coherence=coherence,
                                 **{f"{feature}_data": observed[i, columns[k]]
                                    for k, feature in enumerate(DISTANCE_FEATURES)},
                                 **{f"{feature}_fit": predicted[best, i, k]
                                    for k, feature in enumerate(DISTANCE_FEATURES)}))
            print(f"monkey {monkey}, {name}: best distance {distance[best]:.2f}", flush=True)
    closest, fit_table = pd.DataFrame(rows), pd.DataFrame(fits)
    closest.to_csv(OUT / "closest_sets.csv", index=False, float_format="%.5f")
    fit_table.to_csv(OUT / "closest_fit.csv", index=False, float_format="%.5f")
    report_closest(closest, fit_table)


def report_closest(closest, fit_table):
    pd.set_option("display.width", 250, "display.max_columns", 40)
    shown = ["monkey", "variant", "n_sets", "best_distance", "closest_distance", "jll_iqr_ratio", "beta_iqr_ratio",
             "jll_beta_correlation", "ndt_q25", "ndt_median", "ndt_q75", "threshold_q25", "threshold_median",
             "threshold_q75"]
    print("\nClosest simulated data sets (closest 1%)")
    print(closest[shown].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nBest-fitting set of each variant")
    print(closest[["monkey", "variant", "jll_best", "jlr_best", "beta_best", "ndt_best", "threshold_best"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    table = fit_table.copy()
    for column in table.columns:
        if "rt_" in column:
            table[column] *= 3000
    shown = ["monkey", "variant", "coherence", "accuracy_data", "accuracy_fit", "mean_rt_correct_data",
             "mean_rt_correct_fit", "rt_q10_correct_data", "rt_q10_correct_fit", "rt_q90_correct_data",
             "rt_q90_correct_fit"]
    print("\nBest fit against the data (reaction times in ms)")
    print(table[table["variant"].isin(["thesis priors", "ndt free, threshold free"])][shown]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def iso_lambda_or_nan(jll, target, jlr, noise_sd):
    """beta on the iso-lambda curve, or NaN where the symmetric state it refers to does not exist."""
    try:
        return th.iso_lambda_beta(jll, c.I0, target, jlr=jlr, noise_sd=noise_sd)
    except ValueError:
        return np.nan


def make_figure(summary, samples, checks):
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
    colors = {1: "#2a78d6", 2: "#eb6834"}
    names = list(c.PARAMETER_NAMES)
    jll, jlr, beta = names.index("jll"), names.index("jlr"), names.index("beta")
    sd = th.noise_sd()

    ax = axes[0, 0]
    for monkey in MONKEYS:
        draws = samples[f"monkey{monkey}_seed{FIT_SEEDS[0]}"]
        ax.plot(draws[::4, jll], draws[::4, beta], linestyle="none", marker=".", markersize=3, alpha=0.35,
                color=colors[monkey])
        ax.plot([], [], linestyle="none", marker="o", color=colors[monkey], label=f"Monkey {monkey}: posterior")
        # Theoretical ridge through the posterior median: constant noise-averaged growth rate
        centre = np.median(draws, axis=0)
        target = th.normal_form(centre[jll], centre[beta], c.I0, centre[jlr], sd)["lambda"]
        grid = np.linspace(*c.PRIORS["jll"], 11)
        ax.plot(grid, [iso_lambda_or_nan(value, target, centre[jlr], sd) for value in grid], color=colors[monkey],
                linewidth=1.2, linestyle="--")
    ax.plot([], [], color="#52514e", linewidth=1.2, linestyle="--", label="Theory: iso-λ through the median")
    ax.set_xlim(*c.PRIORS["jll"])
    ax.set(title="(a) Posterior of Jll and β from behaviour", xlabel="Jll", ylabel="β")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    width = 0.38
    for offset, monkey in zip((-width / 2, width / 2), MONKEYS):
        sub = summary[summary["monkey"] == monkey]
        medians = [sub[sub["parameter"] == name]["iqr_ratio"].median() for name in names]
        ax.bar(np.arange(len(names)) + offset, medians, width=width - 0.04, color=colors[monkey],
               label=f"Monkey {monkey}")
        for k, name in enumerate(names):
            values = sub[sub["parameter"] == name]["iqr_ratio"]
            ax.plot(np.full(len(values), k + offset), values, linestyle="none", marker="o", markersize=4,
                    color="#0b0b0b", markerfacecolor="#fcfcfb")
    ax.axhline(1, color="#8a8984", linewidth=1)
    ax.set_xticks(range(len(names)), ["Jll", "Jlr", "ndt", "β"])
    ax.set(title="(b) Posterior width (points: three fits)", ylabel="Posterior IQR / prior IQR")
    ax.legend(frameon=False, fontsize=8)

    ticks = ([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    panels = ((axes[1, 0], "accuracy", 1.0, "(c) Accuracy: data and posterior prediction", "Accuracy"),
              (axes[1, 1], "mean_rt_correct", 3000.0, "(d) Mean correct RT: data and posterior prediction",
               "RT (ms)"))
    for ax, feature, scale, title, ylabel in panels:
        for monkey in MONKEYS:
            sub = checks[(checks["monkey"] == monkey) & (checks["feature"] == feature)].sort_values("coherence")
            x = 100 * sub["coherence"]
            ax.fill_between(x, scale * sub["predicted_low"], scale * sub["predicted_high"], color=colors[monkey],
                            alpha=0.25, linewidth=0)
            ax.plot(x, scale * sub["predicted_median"], color=colors[monkey], linewidth=1.5)
            ax.plot(x, scale * sub["observed"], linestyle="none", marker="o", color=colors[monkey],
                    markeredgecolor="#0b0b0b", label=f"Monkey {monkey}: data")
        ax.plot([], [], color="#52514e", linewidth=1.5, label="Prediction (median, 95% band)")
        ax.set_xscale("symlog", linthresh=3.2)
        ax.set_xticks(*ticks)
        ax.set(title=title, xlabel="Coherence (%)", ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT.parent / "roitman_behaviour.png", dpi=180, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["simulate", "fit", "diagnose", "figure"])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="threads or processes")
    args = parser.parse_args()
    if args.command == "simulate":
        simulate(args.workers)
    elif args.command == "fit":
        fit(args.workers)
    elif args.command == "diagnose":
        diagnose(args.workers)
    else:
        summary, checks = pd.read_csv(OUT / "posterior_summary.csv"), pd.read_csv(OUT / "predictive_check.csv")
        with np.load(OUT / "posterior_samples.npz") as saved:
            samples = {key: saved[key] for key in saved.files}
        make_figure(summary, samples, checks)
        report(summary, checks)


if __name__ == "__main__":
    main()
