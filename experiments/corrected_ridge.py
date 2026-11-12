"""Test whether a corrected (empirically calibrated) Jll-beta ridge is behaviourally degenerate.

For each Jll on a grid, find the beta that makes the model match the anchor point
(Jll, beta) = (0.2609, 1.0) on one statistic at 6.4% coherence, using common random
numbers. Two calibrations are run independently: on median correct RT and on accuracy.
If behaviour depends on (Jll, beta) through one combination only, both give the same beta.

The RT-calibrated points are then simulated with fresh seeds at six coherences and the full
choice x RT distribution is compared with the anchor (chi-square on 13 bins per coherence),
with an anchor-vs-anchor replicate as the null.

    python experiments/corrected_ridge.py [--threshold 15] [--i0 0.3255] [--dt 1] [--tag _name]

Writes results/corrected_ridge{tag}_calibration.csv, _validation.csv, _summary.csv and .png.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from wwparrecdl import constants as c  # noqa: E402
from wwparrecdl import simulate_trials  # noqa: E402
from wwparrecdl import theory as th  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
BASE_SEED = 20261110
JLL_GRID = [0.25, 0.26, 0.27, 0.28, 0.29, 0.30]
CAL_COHERENCE = 0.064  # accuracy is about 0.82 here, away from floor and ceiling
CAL_TRIALS = 20000
CAL_SEEDS = 3
CAL_ITERATIONS = 14
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
VAL_TRIALS = 10000
QUANTILES = [0.1, 0.3, 0.5, 0.7, 0.9]
RATE_COHERENCE = 0.15


def seed_for(*keys):
    """Entropy for the independent random stream of a condition identified by integer keys."""
    return [BASE_SEED, *keys]


def simulate(jll, beta, coherence, n, seed, settings):
    """Trials at one point; ``settings`` holds the threshold, I0 and time step."""
    return simulate_trials(jll, c.REFERENCE_JLR, beta, coherence, n, seed=seed, **settings)


def statistic(times, choices, name):
    """Median correct RT (``name == "median_rt"``) or accuracy over decided trials."""
    correct, error = choices == 1, choices == 0
    if name == "median_rt":
        return np.median(times[correct])
    return correct.sum() / (correct.sum() + error.sum())


def calibrate(job):
    """Bisection on beta so that the statistic matches the anchor under common random numbers.
    Both statistics decrease with beta near the ridge."""
    jll, stat_name, rep, beta_guess, settings = job
    seed = seed_for(1, rep)
    target = statistic(*simulate(*th.REFERENCE, CAL_COHERENCE, CAL_TRIALS, seed, settings), stat_name)

    def gap(beta):
        return statistic(*simulate(jll, beta, CAL_COHERENCE, CAL_TRIALS, seed, settings), stat_name) - target

    lo, hi = beta_guess - 0.02, beta_guess + 0.02
    while gap(lo) < 0:
        lo -= 0.02
    while gap(hi) > 0:
        hi += 0.02
    for _ in range(CAL_ITERATIONS):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return dict(Jll=jll, statistic=stat_name, rep=rep, beta=0.5 * (lo + hi))


def rt_bin_edges(times):
    """Edges at the anchor's RT quantiles; a single bin if there are too few trials."""
    if len(times) < 10:
        return np.array([-np.inf, np.inf])
    return np.r_[-np.inf, np.quantile(times, QUANTILES), np.inf]


def compare(anchor, other):
    """Chi-square homogeneity test on the joint choice x RT distribution: correct-RT bins,
    error-RT bins (edges at the anchor's quantiles) and a non-decision bin."""
    (ta, ca), (to, co) = anchor, other
    edges_c, edges_e = rt_bin_edges(ta[ca == 1]), rt_bin_edges(ta[ca == 0])

    def counts(times, choices):
        return np.r_[np.histogram(times[choices == 1], edges_c)[0],
                     np.histogram(times[choices == 0], edges_e)[0], (choices == -1).sum()]

    table = np.vstack([counts(ta, ca), counts(to, co)])
    table = table[:, table.sum(0) > 0]
    chi2, _, dof, _ = stats.chi2_contingency(table)
    return chi2, dof


def trials_for_power(chi2, dof, n, power=0.8, alpha=0.05):
    """Trials per coherence (in each of two equal samples) for 80% power at alpha = 0.05, using
    the noncentrality per trial estimated as (chi2 - dof) / n. Inf if chi2 <= dof."""
    noncentrality_per_trial = max(chi2 - dof, 0) / n
    if noncentrality_per_trial == 0:
        return np.inf
    critical = stats.chi2.ppf(1 - alpha, dof)
    lo, hi = 1.0, 1e9
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if stats.ncx2.sf(critical, dof, noncentrality_per_trial * mid) < power:
            lo = mid
        else:
            hi = mid
    return hi


def validate(job):
    """Compare one point with the anchor at every coherence, using fresh seeds."""
    label, jll, beta, settings = job
    rows = []
    for k, coh in enumerate(COHERENCES):
        anchor = simulate(*th.REFERENCE, coh, VAL_TRIALS, seed_for(2, k), settings)
        other_seed = seed_for(3, k, round(jll * 1e4), int(label == "replicate"))
        other = simulate(jll, beta, coh, VAL_TRIALS, other_seed, settings)
        times, choices = other
        correct, error = choices == 1, choices == 0
        chi2, dof = compare(anchor, other)
        row = dict(label=label, Jll=jll, beta=beta, coherence=coh,
                   accuracy=correct.sum() / max(correct.sum() + error.sum(), 1),
                   anchor_accuracy=statistic(*anchor, "accuracy"),
                   nondecision_rate=(choices == -1).mean(),
                   median_rt_correct=np.median(times[correct]),
                   anchor_median_rt_correct=np.median(anchor[0][anchor[1] == 1]),
                   ks_correct_rt=stats.ks_2samp(times[correct], anchor[0][anchor[1] == 1]).statistic,
                   chi2=chi2, dof=dof)
        for q in QUANTILES:
            row[f"rt_q{int(q * 100)}_correct"] = np.quantile(times[correct], q)
            row[f"rt_q{int(q * 100)}_error"] = np.quantile(times[error], q) if error.any() else np.nan
        rows.append(row)
    return rows


def make_figure(cal, val, path, settings):
    i0 = settings["i0"]
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.labelcolor": "#52514e", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True, facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
    target = th.normal_form(*th.REFERENCE, i0)["lambda"]

    ax = axes[0, 0]
    jll_fine = np.linspace(0.25, 0.30, 11)
    ax.plot(jll_fine, [th.iso_lambda_beta(j, i0, target) for j in jll_fine], color="#52514e", linestyle="--",
            label="Theory: iso-λ")
    for stat_name, color, marker, label in (("median_rt", "#2a78d6", "o", "Calibrated on median RT"),
                                             ("accuracy", "#eb6834", "s", "Calibrated on accuracy")):
        g = cal[cal["statistic"] == stat_name].groupby("Jll")["beta"]
        offset = -0.0006 if stat_name == "median_rt" else 0.0006
        ax.errorbar(g.mean().index + offset, g.mean(), yerr=g.std(ddof=1), color=color, marker=marker,
                    linestyle="-", capsize=2, label=label)
    ax.plot(*th.REFERENCE, marker="*", markersize=13, color="#1baf7a", linestyle="none", label="Anchor")
    ax.set(title="(a) Ridge through the anchor", xlabel="Jll", ylabel="β")
    ax.legend(frameon=False)

    ridge = val[val["label"] == "ridge"]
    jlls = sorted(ridge["Jll"].unique())
    cmap = plt.get_cmap("viridis")
    colors = {j: cmap(0.1 + 0.8 * i / max(len(jlls) - 1, 1)) for i, j in enumerate(jlls)}

    ax = axes[0, 1]
    anchor_curve = ridge.groupby("coherence")["anchor_median_rt_correct"].mean()
    ax.plot(anchor_curve.index * 100, anchor_curve, color="#0b0b0b", linewidth=4, alpha=0.25, label="Anchor")
    for j in jlls:
        sub = ridge[ridge["Jll"] == j]
        ax.plot(sub["coherence"] * 100, sub["median_rt_correct"], color=colors[j], marker="o", linewidth=1.5,
                markersize=4, label=f"Jll={j:.2f}")
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    ax.set(title="(b) Chronometric, RT-calibrated points", xlabel="Coherence (%)", ylabel="Median correct RT (ms)")
    ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = axes[1, 0]
    anchor_acc = ridge.groupby("coherence")["anchor_accuracy"].mean()
    ax.plot(anchor_acc.index * 100, anchor_acc, color="#0b0b0b", linewidth=4, alpha=0.25, label="Anchor")
    for j in jlls:
        sub = ridge[ridge["Jll"] == j]
        ax.plot(sub["coherence"] * 100, sub["accuracy"], color=colors[j], marker="o", linewidth=1.5,
                markersize=4, label=f"Jll={j:.2f}")
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    ax.set(title="(c) Psychometric, RT-calibrated points", xlabel="Coherence (%)", ylabel="Accuracy")
    ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = axes[1, 1]
    pooled = val.groupby(["label", "Jll"]).agg(chi2=("chi2", "sum"), dof=("dof", "sum")).reset_index()
    pooled["excess"] = pooled["chi2"] / pooled["dof"]
    r = pooled[pooled["label"] == "ridge"]
    ax.plot(r["Jll"], r["excess"], color="#2a78d6", marker="o", label="RT-calibrated point vs anchor")
    null = pooled[pooled["label"] == "replicate"]
    ax.axhline(null["excess"].iloc[0], color="#52514e", linestyle=":", label="Anchor vs anchor (null)")
    crit = stats.chi2.ppf(0.95, null["dof"].iloc[0]) / null["dof"].iloc[0]
    ax.axhline(crit, color="#e34948", linestyle="--", linewidth=1.2, label="p = 0.05 threshold")
    ax.set(title="(d) Distribution mismatch, all coherences", xlabel="Jll",
           ylabel="χ² / degrees of freedom")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"threshold {settings['threshold']:g} Hz, I0 {i0} nA, dt {settings['dt']:g} ms, "
                 f"{VAL_TRIALS} trials per coherence",
                 x=0.01, ha="left", color="#52514e", fontsize=9)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threshold", type=float, default=c.THRESHOLD, help="decision threshold (Hz)")
    parser.add_argument("--i0", type=float, default=c.I0, help="background current I0 (nA)")
    parser.add_argument("--dt", type=float, default=c.DT, help="integration step (ms)")
    parser.add_argument("--tag", default="", help="suffix for output file names")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of threads")
    args = parser.parse_args()
    settings = {"threshold": args.threshold, "i0": args.i0, "dt": args.dt}
    RESULTS.mkdir(exist_ok=True)
    target = th.normal_form(*th.REFERENCE, args.i0)["lambda"]
    iso = {j: th.iso_lambda_beta(j, args.i0, target) for j in JLL_GRID}

    jobs = [(j, s, rep, iso[j], settings)
            for j in JLL_GRID for s in ("median_rt", "accuracy") for rep in range(CAL_SEEDS)]
    with ThreadPoolExecutor(args.workers) as pool:
        cal = pd.DataFrame(list(pool.map(calibrate, jobs)))
        cal["beta_iso_lambda"] = cal["Jll"].map(iso)
        cal.to_csv(RESULTS / f"corrected_ridge{args.tag}_calibration.csv", index=False, float_format="%.6g")
        beta_rt = cal[cal["statistic"] == "median_rt"].groupby("Jll")["beta"].mean()
        val_jobs = [("ridge", j, float(beta_rt[j]), settings) for j in JLL_GRID]
        val_jobs.append(("replicate", th.REFERENCE[0], th.REFERENCE[1], settings))
        val = pd.DataFrame([row for rows in pool.map(validate, val_jobs) for row in rows])
    val["attractor_win_rate_c15"] = [th.winner_attractor_rate(j, b, RATE_COHERENCE, args.i0)
                                     for j, b in zip(val["Jll"], val["beta"])]
    val.to_csv(RESULTS / f"corrected_ridge{args.tag}_validation.csv", index=False, float_format="%.6g")
    make_figure(cal, val, RESULTS / f"corrected_ridge{args.tag}.png", settings)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    summary = cal.groupby(["Jll", "statistic"])["beta"].agg(["mean", "std"]).unstack("statistic")
    summary.columns = [f"beta_{stat}_{agg}" for agg, stat in summary.columns]
    summary["beta_iso_lambda"] = pd.Series(iso)
    print("\nCalibrated beta (mean, sd over common-random-number seeds) and iso-lambda beta")
    print(summary.to_string(float_format=lambda v: f"{v:.5f}"))
    pooled = (val.groupby(["label", "Jll", "beta"])
              .agg(chi2=("chi2", "sum"), dof=("dof", "sum"), attractor_rate=("attractor_win_rate_c15", "first"))
              .reset_index())
    diffs = val.assign(acc_diff=(val["accuracy"] - val["anchor_accuracy"]).abs(),
                       rt_diff=((val["median_rt_correct"] - val["anchor_median_rt_correct"]).abs()
                                / val["anchor_median_rt_correct"]))
    agg = diffs.groupby(["label", "Jll"]).agg(max_abs_acc_diff=("acc_diff", "max"),
                                             max_rel_rt_diff=("rt_diff", "max"),
                                             max_ks_correct=("ks_correct_rt", "max")).reset_index()
    pooled = pooled.merge(agg, on=["label", "Jll"])
    pooled["p_value"] = stats.chi2.sf(pooled["chi2"], pooled["dof"])
    pooled["trials_for_80pct_power"] = [trials_for_power(c, d, VAL_TRIALS)
                                        for c, d in zip(pooled["chi2"], pooled["dof"])]
    print("\nValidation with fresh seeds (pooled over six coherences)")
    print(pooled.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    pooled.to_csv(RESULTS / f"corrected_ridge{args.tag}_summary.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
