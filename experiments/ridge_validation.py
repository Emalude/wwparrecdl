"""Validate the predicted Jll-beta ridge in the reduced Wong & Wang (2006) simulator.

Simulates ridge points A, B, C and off-ridge controls B+, B- across coherence, then
writes results/ridge_validation{tag}.csv and .png and prints the pairwise comparison table.

    python experiments/ridge_validation.py [--threshold 15] [--i0 0.3255] [--dt 1] [--tag _name]

A, B, C lie on the iso-lambda curve through (Jll, beta) = (0.2609, 1.0) for the given I0.
"""
import argparse
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wwparrecdl import constants as c  # noqa: E402
from wwparrecdl import simulate_trials  # noqa: E402
from wwparrecdl import theory as th  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
BASE_SEED = 20261105
N_TRIALS = 5000
N_BOOT = 500
JLR = c.REFERENCE_JLR
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
# Prediction 4 is stated at 15% coherence. This level is used only for that
# comparison and panel (d), and is excluded from the curves and pairwise table.
RATE_COHERENCE = 0.15
PAIRS = [("A", "B"), ("B", "C"), ("A", "C"), ("B", "B+"), ("B", "B-")]
QUANTILES = [0.1, 0.3, 0.5, 0.7, 0.9]

STYLE = {
    "A": dict(color="#2a78d6", marker="o", linestyle="-"),
    "B": dict(color="#eb6834", marker="s", linestyle="-"),
    "C": dict(color="#1baf7a", marker="^", linestyle="-"),
    "B+": dict(color="#52514e", marker="v", linestyle="--"),
    "B-": dict(color="#52514e", marker="D", linestyle=":"),
}


def ridge_points(i0):
    """A, B, C on the iso-lambda curve through the reference point; B+/- shift beta by 0.01.
    Rounded to 4 decimals, which reproduces the points of the original analysis for I0 = 0.3255."""
    target = th.normal_form(*th.REFERENCE, i0)["lambda"]
    points = {name: (jll, round(float(th.iso_lambda_beta(jll, i0, target)), 4))
              for name, jll in (("A", 0.250), ("B", 0.270), ("C", 0.300))}
    jll_b, beta_b = points["B"]
    points["B+"] = (jll_b, round(beta_b + 0.01, 4))
    points["B-"] = (jll_b, round(beta_b - 0.01, 4))
    return points


def condition_seed(set_index, coh_index):
    """Entropy for the independent random stream of one condition."""
    return [BASE_SEED, set_index, coh_index]


def bootstrap_se_median(values, rng):
    if len(values) < 2:
        return np.nan
    samples = rng.choice(values, size=(N_BOOT, len(values)), replace=True)
    return float(np.median(samples, axis=1).std(ddof=1))


def summarise(name, jll, beta, coherence, seed, threshold, i0, dt):
    """Simulate one condition and return its behavioural and firing-rate statistics."""
    times, choices, rates = simulate_trials(jll, JLR, beta, coherence, N_TRIALS, threshold=threshold,
                                            i0=i0, dt=dt, seed=seed, record_rates=True)
    correct, error = choices == 1, choices == 0
    decided = correct | error
    accuracy = correct.sum() / decided.sum() if decided.any() else np.nan
    row = {
        "set": name, "Jll": jll, "Jlr": JLR, "beta": beta, "coherence": coherence,
        "seed": "-".join(map(str, seed)), "n_trials": N_TRIALS,
        "n_correct": int(correct.sum()), "n_error": int(error.sum()),
        "accuracy": accuracy,
        "accuracy_se": np.sqrt(accuracy * (1 - accuracy) / decided.sum()) if decided.any() else np.nan,
        "nondecision_rate": 1 - decided.mean(),
    }
    rng = np.random.default_rng(seed)
    for label, mask in (("correct", correct), ("error", error)):
        rts = times[mask].astype(float)
        row[f"mean_rt_{label}"] = rts.mean() if len(rts) else np.nan
        for q in QUANTILES:
            row[f"rt_q{int(q * 100)}_{label}"] = np.quantile(rts, q) if len(rts) else np.nan
        row[f"median_rt_se_{label}"] = bootstrap_se_median(rts, rng)

    winner, loser = rates["winner_at_decision"], rates["loser_at_decision"]
    row["win_rate_at_decision"] = np.nanmean(winner) if decided.any() else np.nan
    row["win_rate_at_decision_se"] = (
        np.nanstd(winner, ddof=1) / np.sqrt(decided.sum()) if decided.sum() > 1 else np.nan
    )
    row["lose_rate_at_decision"] = np.nanmean(loser) if decided.any() else np.nan
    row["mean_rate_first100_correct_pop"] = np.nanmean(rates["pop1_mean_first_100ms"])
    row["mean_rate_first100_error_pop"] = np.nanmean(rates["pop2_mean_first_100ms"])
    row["baseline_rate_first100"] = 0.5 * (row["mean_rate_first100_correct_pop"]
                                           + row["mean_rate_first100_error_pop"])
    row["rate_at_100ms_correct_pop"] = np.nanmean(rates["pop1_at_100ms"])
    row["rate_at_100ms_error_pop"] = np.nanmean(rates["pop2_at_100ms"])
    row["n_decided_before_100ms"] = int((decided & (times < 100)).sum())
    return row


def run_all(points, threshold, i0, dt):
    """Simulate every parameter set at every coherence; one row per condition."""
    coherences = COHERENCES + [RATE_COHERENCE]
    rows = []
    for (i, (name, (jll, beta))), (j, coh) in product(enumerate(points.items()), enumerate(coherences)):
        row = summarise(name, jll, beta, coh, condition_seed(i, j), threshold, i0, dt)
        row["in_main_design"] = coh in COHERENCES
        row.update(th.normal_form(jll, beta, i0))
        row["threshold"], row["I0"], row["dt"] = threshold, i0, dt
        row["attractor_win_rate"] = (th.winner_attractor_rate(jll, beta, coh, i0)
                                     if coh == RATE_COHERENCE else np.nan)
        rows.append(row)
        print(f"{name:3s} c={coh:.3f} acc={row['accuracy']:.3f} "
              f"nondec={row['nondecision_rate']:.3f} "
              f"medRT={row['rt_q50_correct']:.0f} ms", flush=True)
    return pd.DataFrame(rows)


def pair_table(df):
    """Largest accuracy and median-RT differences between pairs of parameter sets."""
    main = df[df["in_main_design"]]
    records = []
    for left, right in PAIRS:
        l_df = main[main["set"] == left].set_index("coherence")
        r_df = main[main["set"] == right].set_index("coherence")
        acc_diff = (l_df["accuracy"] - r_df["accuracy"]).abs()
        acc_se = np.hypot(l_df["accuracy_se"], r_df["accuracy_se"])
        rt_rel = ((l_df["rt_q50_correct"] - r_df["rt_q50_correct"]).abs()
                  / l_df["rt_q50_correct"])
        rt_se = np.hypot(l_df["median_rt_se_correct"], r_df["median_rt_se_correct"]) / l_df["rt_q50_correct"]
        records.append({
            "pair": f"{left} vs {right}",
            "max_abs_diff_accuracy": acc_diff.max(),
            "at_c_acc": acc_diff.idxmax(),
            "se_of_diff_acc": acc_se[acc_diff.idxmax()],
            "max_rel_diff_median_rt": rt_rel.max(),
            "at_c_rt": rt_rel.idxmax(),
            "se_of_diff_rt": rt_se[rt_rel.idxmax()],
        })
    return pd.DataFrame(records)


def make_figure(df, path):
    main = df[df["in_main_design"]]
    names = list(dict.fromkeys(df["set"]))
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.labelcolor": "#52514e", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True, facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")

    ax = axes[0, 0]
    for name in names:
        sub = main[main["set"] == name].sort_values("coherence")
        ax.errorbar(sub["coherence"] * 100, sub["accuracy"], yerr=1.96 * sub["accuracy_se"],
                    label=name, capsize=0, **STYLE[name])
    ax.set(title="(a) Psychometric", xlabel="Coherence (%)", ylabel="Accuracy")
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    ax.legend(frameon=False, title="Parameter set")

    ax = axes[0, 1]
    for name in names:
        sub = main[main["set"] == name].sort_values("coherence")
        ax.errorbar(sub["coherence"] * 100, sub["rt_q50_correct"],
                    yerr=1.96 * sub["median_rt_se_correct"], label=name, capsize=0, **STYLE[name])
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    ax.set(title="(b) Chronometric", xlabel="Coherence (%)", ylabel="Median correct RT (ms)")
    ax.legend(frameon=False, title="Parameter set")

    ax = axes[1, 0]
    c128 = main[main["coherence"] == 0.128]
    for name in ("A", "B", "C"):
        row = c128[c128["set"] == name].iloc[0]
        style = STYLE[name]
        for q in QUANTILES:
            tag = f"rt_q{int(q * 100)}"
            ax.plot([1 - row["accuracy"], row["accuracy"]], [row[f"{tag}_error"], row[f"{tag}_correct"]],
                    color=style["color"], linewidth=1, alpha=0.6, linestyle="-",
                    marker=style["marker"], label=name if q == QUANTILES[0] else None)
    ax.set(title="(c) Quantile-probability at 12.8% coherence",
           xlabel="Response probability (left: error, right: correct)", ylabel="RT quantile, 0.1 to 0.9 (ms)")
    ax.legend(frameon=False, title="Parameter set")

    ax = axes[1, 1]
    rates = df[df["coherence"] == RATE_COHERENCE]
    ridge = rates[rates["set"].isin(["A", "B", "C"])].sort_values("Jll")
    series = (
        ("attractor_win_rate", "#52514e", "o", "--", "Theory: winner attractor"),
        ("win_rate_at_decision", "#2a78d6", "o", "-", "Simulated: winner at decision"),
        ("H_star", "#1baf7a", "^", "-", "Theory: H(x*) at c=0"),
        ("baseline_rate_first100", "#eb6834", "s", "-", "Simulated: first 100 ms mean"),
    )
    for column, color, marker, linestyle, label in series:
        ax.plot(ridge["Jll"], ridge[column], color=color, marker=marker, linestyle=linestyle, label=label)
        for name, off_marker in (("B+", "v"), ("B-", "D")):
            row = rates[rates["set"] == name].iloc[0]
            ax.plot([row["Jll"]], [row[column]], color=color, marker=off_marker,
                    linestyle="none", markerfacecolor="none", markeredgewidth=1.5)
    for _, row in ridge.iterrows():
        ax.annotate(row["set"], (row["Jll"], row["attractor_win_rate"]), textcoords="offset points",
                    xytext=(-9, 5), ha="center", color="#52514e", fontsize=9)
    ax.plot([], [], color="#52514e", marker="v", linestyle="none", markerfacecolor="none",
            markeredgewidth=1.5, label="B+ (hollow)")
    ax.plot([], [], color="#52514e", marker="D", linestyle="none", markerfacecolor="none",
            markeredgewidth=1.5, label="B- (hollow)")
    ax.set_ylim(0, 40)
    ax.set(title="(d) Firing rates along the ridge at 15% coherence", xlabel="Jll", ylabel="Rate (Hz)")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.31), ncol=2, fontsize=8)

    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threshold", type=float, default=c.THRESHOLD, help="decision threshold (Hz)")
    parser.add_argument("--i0", type=float, default=c.I0, help="background current I0 (nA); sigma = I0/16.275")
    parser.add_argument("--dt", type=float, default=c.DT, help="integration step (ms)")
    parser.add_argument("--tag", default="", help="suffix for output file names")
    args = parser.parse_args()
    points = ridge_points(args.i0)
    print(f"threshold {args.threshold} Hz, I0 {args.i0} nA, dt {args.dt} ms, points {points}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    df = run_all(points, args.threshold, args.i0, args.dt)
    df.to_csv(RESULTS / f"ridge_validation{args.tag}.csv", index=False, float_format="%.6g")
    make_figure(df, RESULTS / f"ridge_validation{args.tag}.png")

    pd.set_option("display.width", 160, "display.max_columns", 30)
    print("\nPairwise differences across the six main coherences")
    print(pair_table(df).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nTheory at the lowest symmetric fixed point, and simulated rates at 15% coherence")
    cols = ["set", "Jll", "beta", "lambda", "g", "S_star", "H_star", "n_symmetric_fixed_points",
            "attractor_win_rate", "win_rate_at_decision", "baseline_rate_first100", "rate_at_100ms_correct_pop",
            "rate_at_100ms_error_pop", "nondecision_rate"]
    print(df[df["coherence"] == RATE_COHERENCE][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
