"""Estimate posteriors under many experimental designs and measure what each design identifies.

For every design (a set of coherences, a number of trials per coherence, one or two
decision thresholds) a neural posterior estimator is trained on the simulation bank
(design_bank.py, which must be run first for both thresholds). On 1,000 held-out
parameter sets it reports, for each parameter:

* the posterior standard deviation relative to the prior's;
* for jll and beta, the same when jlr and ndt are known (the conditional posterior);
* R^2 between posterior mean and true value;
* the coverage of central 50% and 90% posterior intervals (calibration);

and the posterior correlation between jll and beta. It also infers the posterior for a
synthetic observation at the anchor (jll 0.2609, jlr 0.0497, ndt 300 ms, beta 1) under a
few designs, with a posterior predictive check.

    python experiments/posterior_design.py
    python experiments/posterior_design.py --figure-only    # redraw the figure from saved results

Writes results/design/posterior_design.csv, posterior_anchor.npz and posterior_design.png.
About 20 minutes on 10 cores.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wwparrecdl import constants as c
from wwparrecdl.datasets import simulate_design_features

OUT = Path(__file__).resolve().parent / "results" / "design"
BASE_SEED = 20261114
THRESHOLDS = (15.0, 10.0)
N_TEST = 1000
N_POSTERIOR_SAMPLES = 1000
MAX_EPOCHS = 400
N_CONDITIONAL = 200  # test sets used for the conditional posterior
GRID = 60  # points per axis of the (jll, beta) grid on which it is evaluated
ANCHOR = np.array([c.REFERENCE_JLL, c.REFERENCE_JLR, 300.0, c.REFERENCE_BETA])

#: Coherence sets, as percentages.
COHERENCE_SETS = {
    "12.8": [12.8],
    "3.2 + 12.8": [3.2, 12.8],
    "12.8 + 51.2": [12.8, 51.2],
    "25.6 + 51.2": [25.6, 51.2],
    "0 to 12.8": [0.0, 3.2, 6.4, 12.8],
    "all six": [0.0, 3.2, 6.4, 12.8, 25.6, 51.2],
}
#: Sets also run with both thresholds: an idealised speed-accuracy manipulation, in
#: which the two thresholds are known and all other parameters are shared.
TWO_THRESHOLD_SETS = ("12.8", "all six")
#: Designs for which the anchor posterior is stored: (coherence set, trials, thresholds).
ANCHOR_DESIGNS = [("12.8", 2000, (15.0,)), ("0 to 12.8", 2000, (15.0,)), ("all six", 2000, (15.0,)),
                  ("all six", 2000, (15.0, 10.0)), ("all six", 250, (15.0,))]


def load_bank():
    """Features of both thresholds on the parameter sets that are valid at both."""
    banks = {threshold: np.load(OUT / f"bank_thr{threshold:g}.npz") for threshold in THRESHOLDS}
    first = banks[THRESHOLDS[0]]
    valid = np.logical_and.reduce([banks[t]["valid"] for t in THRESHOLDS])
    return {
        "parameters": first["parameters"][valid],
        "features": {t: banks[t]["features"][valid] for t in THRESHOLDS},
        "coherences": np.round(first["coherences"] * 100, 1).tolist(),
        "trial_counts": first["trial_counts"].tolist(),
        "n_draws": len(valid),
    }


def design_inputs(features, bank, coherence_set, n_trials, thresholds):
    """Concatenate the features of the design's conditions: one row per parameter set."""
    columns = [bank["coherences"].index(value) for value in COHERENCE_SETS[coherence_set]]
    level = bank["trial_counts"].index(n_trials)
    return np.concatenate([features[t][:, columns, level, :].reshape(len(features[t]), -1) for t in thresholds], 1)


def anchor_observation(bank):
    """Features of one simulated experiment at the anchor, for every condition in the bank."""
    seeds = np.random.SeedSequence([BASE_SEED, 1]).spawn(len(THRESHOLDS))
    return {t: simulate_design_features(ANCHOR[None], np.array(bank["coherences"]) / 100, bank["trial_counts"],
                                        seeds=[seed], threshold=t)
            for t, seed in zip(THRESHOLDS, seeds)}


def fit_design(job):
    """Train the estimator for one design and evaluate it; returns (metric rows, anchor samples)."""
    import torch
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn

    coherence_set, n_trials, thresholds, theta, x, x_anchor, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = time.time()

    # Standardise the inputs with training statistics and drop constant columns
    # (for example accuracy at a coherence where every parameter set is at ceiling).
    mean, sd = x[N_TEST:].mean(0), x[N_TEST:].std(0)
    keep = sd > 1e-8
    scale = lambda values: torch.tensor((values[:, keep] - mean[keep]) / sd[keep], dtype=torch.float32)  # noqa: E731
    x_test, x_train, x_obs = scale(x[:N_TEST]), scale(x[N_TEST:]), scale(x_anchor)

    # The density is estimated for u = logit((theta - low) / (high - low)), so that every
    # posterior sample lies inside the prior box.
    low = np.array([c.PRIORS[name][0] for name in c.PARAMETER_NAMES])
    width = np.array([c.PRIORS[name][1] for name in c.PARAMETER_NAMES]) - low
    unit = np.clip((theta - low) / width, 1e-6, 1 - 1e-6)
    u = torch.tensor(np.log(unit / (1 - unit)), dtype=torch.float32)
    to_theta = lambda values: low + width / (1 + np.exp(-values.numpy().astype(float)))  # noqa: E731

    network = posterior_nn(model="nsf", hidden_features=64, num_transforms=5, z_score_x="none")
    inference = NPE(density_estimator=network, show_progress_bars=False)
    estimator = inference.append_simulations(u[N_TEST:], x_train).train(
        training_batch_size=256, stop_after_epochs=20, max_num_epochs=MAX_EPOCHS)

    with torch.no_grad():
        log_prob_u = estimator.log_prob(u[:N_TEST].unsqueeze(0), condition=x_test)[0].numpy().astype(float)
        samples = to_theta(estimator.sample((N_POSTERIOR_SAMPLES,), condition=x_test))
        anchor_samples = to_theta(estimator.sample((4000,), condition=x_obs))[:, 0, :]
    # Change of variables from u to theta: du/dtheta = 1 / (width * p * (1 - p))
    log_prob = float((log_prob_u - np.log(width * unit[:N_TEST] * (1 - unit[:N_TEST])).sum(1)).mean())
    truth = theta[:N_TEST]
    jll, beta = c.PARAMETER_NAMES.index("jll"), c.PARAMETER_NAMES.index("beta")

    # Conditional posterior of (jll, beta) with jlr and ndt at their true values, on a grid.
    axis = (np.arange(GRID) + 0.5) / GRID
    p_jll, p_beta = (values.ravel() for values in np.meshgrid(axis, axis, indexing="ij"))
    grid_unit = np.repeat(unit[None, :N_CONDITIONAL], GRID * GRID, axis=0)
    grid_unit[:, :, jll], grid_unit[:, :, beta] = p_jll[:, None], p_beta[:, None]
    with torch.no_grad():
        grid_log_prob = estimator.log_prob(torch.tensor(np.log(grid_unit / (1 - grid_unit)), dtype=torch.float32),
                                           condition=x_test[:N_CONDITIONAL]).numpy().astype(float)
    grid_log_prob -= np.log(p_jll * (1 - p_jll) * p_beta * (1 - p_beta))[:, None]
    weights = np.exp(grid_log_prob - grid_log_prob.max(0))
    weights /= weights.sum(0)
    conditional_sd = {}
    for index, position in ((jll, p_jll), (beta, p_beta)):
        mean = (weights * position[:, None]).sum(0)
        conditional_sd[index] = width[index] * np.sqrt((weights * (position[:, None] - mean) ** 2).sum(0))
    post_mean, post_sd = samples.mean(0), samples.std(0)
    prior_sd = theta.std(0)
    ranks = (samples < truth[None]).mean(0)  # posterior CDF at the true value
    centred = samples - post_mean[None]
    correlation = (centred[:, :, jll] * centred[:, :, beta]).mean(0) / (post_sd[:, jll] * post_sd[:, beta])

    base = dict(coherence_set=coherence_set, n_coherences=len(COHERENCE_SETS[coherence_set]), n_trials=n_trials,
                thresholds="+".join(f"{t:g}" for t in thresholds),
                total_trials=n_trials * len(COHERENCE_SETS[coherence_set]) * len(thresholds),
                n_inputs=int(keep.sum()), n_train=len(theta) - N_TEST, epochs=inference.summary["epochs_trained"][-1],
                log_posterior_at_truth=log_prob, jll_beta_correlation=float(np.median(correlation)),
                minutes=(time.time() - start) / 60)
    rows = []
    for k, name in enumerate(c.PARAMETER_NAMES):
        rows.append(dict(base, parameter=name,
                         sd_ratio=float(np.median(post_sd[:, k]) / prior_sd[k]),
                         sd_ratio_given_others=(float(np.median(conditional_sd[k]) / prior_sd[k])
                                                if k in conditional_sd else np.nan),
                         r2=float(np.corrcoef(post_mean[:, k], truth[:, k])[0, 1] ** 2),
                         coverage_50=float(((ranks[:, k] > 0.25) & (ranks[:, k] < 0.75)).mean()),
                         coverage_90=float(((ranks[:, k] > 0.05) & (ranks[:, k] < 0.95)).mean())))
    return rows, anchor_samples


def posterior_predictive_check(anchor_samples, observed, bank, n_draws=200):
    """Fraction of the observed features inside the 95% posterior predictive interval.

    Uses the design with all six coherences and 2,000 trials at 15 Hz.
    """
    rng = np.random.default_rng([BASE_SEED, 2])
    draws = anchor_samples[rng.choice(len(anchor_samples), n_draws, replace=False)].astype(float)
    simulated = simulate_design_features(draws, np.array(bank["coherences"]) / 100, [2000], workers=os.cpu_count(),
                                         seeds=np.random.SeedSequence([BASE_SEED, 3]).spawn(n_draws))[:, :, 0, :]
    target = observed[15.0][0, :, bank["trial_counts"].index(2000), :]
    low, high = np.quantile(simulated, [0.025, 0.975], axis=0)
    defined = (target != -1) & (simulated.std(0) > 0)
    inside = (target >= low) & (target <= high)
    return float(inside[defined].mean()), int(defined.sum())


def make_figure(df, anchors, bank, path):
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
    colors = dict(zip(COHERENCE_SETS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
    markers = dict(zip(COHERENCE_SETS, ["o", "s", "^", "D", "v", "P"]))
    single = df[df["thresholds"] == "15"]

    for ax, parameter, title in ((axes[0, 0], "jll", "(a) Posterior width of Jll"),
                                 (axes[0, 1], "beta", "(b) Posterior width of β")):
        for name in COHERENCE_SETS:
            sub = single[(single["coherence_set"] == name) & (single["parameter"] == parameter)].sort_values("n_trials")
            ax.plot(sub["n_trials"], sub["sd_ratio"], color=colors[name], marker=markers[name], label=name)
        for name in TWO_THRESHOLD_SETS:
            sub = df[(df["thresholds"] == "15+10") & (df["coherence_set"] == name)
                     & (df["parameter"] == parameter)].sort_values("n_trials")
            ax.plot(sub["n_trials"], sub["sd_ratio"], color=colors[name], marker=markers[name], linestyle=":",
                    markerfacecolor="none", label=f"{name}, two thresholds")
        ax.set_xscale("log")
        ax.set_xticks(bank["trial_counts"], [str(n) for n in bank["trial_counts"]])
        ax.minorticks_off()
        ax.set_ylim(0, 1.05)
        ax.set(title=title, xlabel="Trials per coherence", ylabel="Posterior SD / prior SD")
    axes[0, 1].legend(frameon=False, fontsize=8, title="Coherences (%)", title_fontsize=8, ncol=2,
                      loc="lower left")

    ax = axes[1, 0]
    for name in COHERENCE_SETS:
        sub = single[(single["coherence_set"] == name) & (single["parameter"] == "jll")].sort_values("n_trials")
        ax.plot(sub["n_trials"], sub["jll_beta_correlation"], color=colors[name], marker=markers[name], label=name)
    ax.set_xscale("log")
    ax.set_xticks(bank["trial_counts"], [str(n) for n in bank["trial_counts"]])
    ax.minorticks_off()
    ax.set_ylim(-1.02, 0)
    ax.set(title="(c) Posterior correlation between Jll and β", xlabel="Trials per coherence",
           ylabel="Median correlation")

    ax = axes[1, 1]
    jll, beta = c.PARAMETER_NAMES.index("jll"), c.PARAMETER_NAMES.index("beta")
    shown = [("12.8", 2000, (15.0,)), ("0 to 12.8", 2000, (15.0,)), ("all six", 2000, (15.0,))]
    for key in shown:
        samples = anchors[key]
        ax.plot(samples[::4, jll], samples[::4, beta], linestyle="none", marker=".", markersize=3, alpha=0.35,
                color=colors[key[0]])
        ax.plot([], [], linestyle="none", marker="o", markersize=5, color=colors[key[0]],
                label=f"Coherences: {key[0]}")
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


def anchor_key(coherence_set, n_trials, thresholds):
    return f"{coherence_set}|{n_trials}|{'+'.join(f'{t:g}' for t in thresholds)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2), help="number of processes")
    parser.add_argument("--figure-only", action="store_true", help="redraw the figure from saved results")
    args = parser.parse_args()
    bank = load_bank()
    if args.figure_only:
        with np.load(OUT / "posterior_anchor.npz") as saved:
            anchors = {design: saved[anchor_key(*design)] for design in ANCHOR_DESIGNS}
        make_figure(pd.read_csv(OUT / "posterior_design.csv", dtype={"thresholds": str}), anchors, bank,
                    OUT.parent / "posterior_design.png")
        return
    theta = bank["parameters"]
    observed = anchor_observation(bank)
    print(f"{len(theta)} of {bank['n_draws']} parameter sets are valid at both thresholds; "
          f"{N_TEST} are held out for testing", flush=True)

    designs = [(name, n, (15.0,)) for name in COHERENCE_SETS for n in bank["trial_counts"]]
    designs += [(name, n, THRESHOLDS) for name in TWO_THRESHOLD_SETS for n in bank["trial_counts"]]
    jobs = [(name, n, thresholds, theta, design_inputs(bank["features"], bank, name, n, thresholds),
             design_inputs(observed, bank, name, n, thresholds), BASE_SEED + index)
            for index, (name, n, thresholds) in enumerate(designs)]

    rows, anchors = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for design, (design_rows, anchor_samples) in zip(designs, pool.map(fit_design, jobs)):
            rows += design_rows
            anchors[design] = anchor_samples
            print(f"{design[0]:>12s}  n={design[1]:4d}  thresholds {design_rows[0]['thresholds']:>5s}  "
                  f"jll sd ratio {design_rows[0]['sd_ratio']:.2f}  ({design_rows[0]['minutes']:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "posterior_design.csv", index=False, float_format="%.4f")
    np.savez_compressed(OUT / "posterior_anchor.npz", anchor=ANCHOR,
                        **{anchor_key(*design): anchors[design] for design in ANCHOR_DESIGNS})
    make_figure(df, anchors, bank, OUT.parent / "posterior_design.png")

    pd.set_option("display.width", 220, "display.max_rows", 300)
    for parameter in ("jll", "beta"):
        sub = df[df["parameter"] == parameter]
        for column, label in (("sd_ratio", ""), ("sd_ratio_given_others", ", with jlr and ndt known")):
            print(f"\nPosterior SD / prior SD of {parameter}{label}")
            print(sub.pivot(index=["thresholds", "coherence_set"], columns="n_trials", values=column)
                  .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nMedian posterior correlation between jll and beta")
    correlation = df[df["parameter"] == "jll"].pivot(index=["thresholds", "coherence_set"], columns="n_trials",
                                                     values="jll_beta_correlation")
    print(correlation.to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nCoverage of central intervals, mean over designs (nominal 0.50 and 0.90)")
    print(df.groupby("parameter")[["coverage_50", "coverage_90"]].agg(["mean", "min", "max"])
          .to_string(float_format=lambda v: f"{v:.3f}"))
    inside, n_features = posterior_predictive_check(anchors[("all six", 2000, (15.0,))], observed, bank)
    print(f"\nPosterior predictive check at the anchor (all six coherences, 2,000 trials, 15 Hz): "
          f"{inside:.0%} of {n_features} observed features lie inside the 95% predictive interval")


if __name__ == "__main__":
    main()
