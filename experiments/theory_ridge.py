"""Compare theoretical predictions of the jll-beta ridge with the simulated one.

Three predictions of the beta that compensates a change of jll are compared with the
ridge calibrated on simulated behaviour (corrected_ridge.py, which must be run first):

* iso-lambda: constant growth rate of the decision mode in the noiseless model;
* noise-averaged iso-lambda: the same with the noise-averaged transfer function;
* reduced model: equal mean correct decision time at 6.4% coherence in the
  one-dimensional reduced model, which also depends on the threshold.

The script also checks the reduced model against simulation at the anchor, and compares
the predicted and simulated change of reaction time with coherence along the ridge.

    python experiments/theory_ridge.py

Writes results/theory_ridge.csv, theory_anchor.csv, theory_divergence.csv and
theory_ridge.png.
"""
import argparse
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
BASE_SEED = 20261113
JLL_GRID = [0.25, 0.26, 0.27, 0.28, 0.29, 0.30]
THRESHOLDS = [15.0, 10.0]
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
CAL_COHERENCE = 0.064  # as in corrected_ridge.py
ANCHOR_TRIALS = 20000
I0 = c.I0
COLORS = {15.0: "#2a78d6", 10.0: "#eb6834"}


def reduced_ridge_beta(jll, threshold, guess):
    """beta at which the reduced model's mean correct time at CAL_COHERENCE equals the anchor's."""
    target = th.decision_statistics(*th.REFERENCE, CAL_COHERENCE, threshold=threshold)["mean_time_correct"]

    def gap(beta):
        return th.decision_statistics(jll, beta, CAL_COHERENCE, threshold=threshold)["mean_time_correct"] - target

    lo, hi = guess - 0.003, guess + 0.003  # the time decreases with beta
    while gap(lo) < 0:
        lo -= 0.003
    while gap(hi) > 0:
        hi += 0.003
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ridges():
    """Empirical and predicted beta at each jll and threshold."""
    sd = th.noise_sd(I0)
    target = th.normal_form(*th.REFERENCE, I0)["lambda"]
    target_averaged = th.normal_form(*th.REFERENCE, I0, noise_sd=sd)["lambda"]
    rows = []
    for threshold in THRESHOLDS:
        calibration = pd.read_csv(RESULTS / f"corrected_ridge_thr{threshold:g}_calibration.csv")
        empirical = calibration[calibration["statistic"] == "median_rt"].groupby("Jll")["beta"]
        for jll in JLL_GRID:
            averaged = th.iso_lambda_beta(jll, I0, target_averaged, noise_sd=sd)
            beta_empirical = empirical.mean()[jll]
            model = th.reduced_model(jll, beta_empirical, threshold=threshold)
            rows.append({
                "threshold": threshold, "Jll": jll,
                "beta_simulated": beta_empirical, "beta_simulated_sd": empirical.std(ddof=1)[jll],
                "beta_iso_lambda": th.iso_lambda_beta(jll, I0, target),
                "beta_iso_lambda_noise": averaged,
                "beta_reduced_model": reduced_ridge_beta(jll, threshold, averaged),
                "lambda_on_simulated_ridge": model["lambda"], "gain_on_simulated_ridge": model["gain"],
            })
    return pd.DataFrame(rows)


def anchor_check():
    """Reduced-model predictions against simulation at the anchor."""
    rows = []
    for i, threshold in enumerate(THRESHOLDS):
        for k, coherence in enumerate(COHERENCES):
            times, choices = simulate_trials(c.REFERENCE_JLL, c.REFERENCE_JLR, c.REFERENCE_BETA, coherence,
                                             ANCHOR_TRIALS, threshold=threshold, seed=[BASE_SEED, i, k])
            correct, decided = choices == 1, choices != -1
            predicted = th.decision_statistics(*th.REFERENCE, coherence, threshold=threshold)
            rows.append({
                "threshold": threshold, "coherence": coherence,
                "accuracy_simulated": correct.sum() / decided.sum(), "accuracy_predicted": predicted["accuracy"],
                "mean_rt_correct_simulated": times[correct].mean(),
                "mean_rt_correct_predicted": predicted["mean_time_correct"],
                "nondecision_rate_simulated": 1 - decided.mean(),
            })
    return pd.DataFrame(rows)


def divergence(ridge):
    """Change of reaction time relative to the anchor, by coherence, along each ridge.

    Simulated values are median correct RTs on the simulated ridge; predicted values are
    mean correct times of the reduced model on its own ridge. Both ridges match the anchor
    at CAL_COHERENCE by construction.
    """
    rows = []
    for threshold in THRESHOLDS:
        validation = pd.read_csv(RESULTS / f"corrected_ridge_thr{threshold:g}_validation.csv")
        validation = validation[validation["label"] == "ridge"]
        betas = ridge[ridge["threshold"] == threshold].set_index("Jll")["beta_reduced_model"]
        for coherence in COHERENCES:
            anchor = th.decision_statistics(*th.REFERENCE, coherence, threshold=threshold)["mean_time_correct"]
            for jll in JLL_GRID:
                predicted = th.decision_statistics(jll, betas[jll], coherence, threshold=threshold)
                simulated = validation[np.isclose(validation["Jll"], jll)
                                       & np.isclose(validation["coherence"], coherence)].iloc[0]
                rows.append({
                    "threshold": threshold, "Jll": jll, "coherence": coherence,
                    "rt_change_predicted": predicted["mean_time_correct"] / anchor - 1,
                    "rt_change_simulated": simulated["median_rt_correct"] / simulated["anchor_median_rt_correct"] - 1,
                })
    return pd.DataFrame(rows)


def make_figure(ridge, anchor, div, path):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.labelcolor": "#52514e", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True, facecolor="#fcfcfb")
    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
    ticks = ([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])

    ax = axes[0, 0]
    sub = ridge[ridge["threshold"] == 15.0]
    series = (("beta_iso_lambda", "#52514e", "--", "o", "Iso-λ, noiseless"),
              ("beta_iso_lambda_noise", "#1baf7a", "-", "^", "Iso-λ, noise-averaged"),
              ("beta_reduced_model", "#2a78d6", "-", "s", "Reduced model"))
    for column, color, linestyle, marker, label in series:
        ax.plot(sub["Jll"], 1000 * (sub[column] - sub["beta_simulated"]), color=color, linestyle=linestyle,
                marker=marker, label=label)
    ax.axhline(0, color="#8a8984", linewidth=1)
    ax.set(title="(a) Error of the predicted ridge, 15 Hz", xlabel="Jll",
           ylabel="Predicted − simulated β (×10⁻³)")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    sub = ridge[ridge["threshold"] == 10.0]
    for column, color, linestyle, marker, label in series:
        ax.plot(sub["Jll"], 1000 * (sub[column] - sub["beta_simulated"]), color=color, linestyle=linestyle,
                marker=marker, label=label)
    ax.axhline(0, color="#8a8984", linewidth=1)
    ax.set(title="(b) Error of the predicted ridge, 10 Hz", xlabel="Jll",
           ylabel="Predicted − simulated β (×10⁻³)")
    ax.set_ylim(axes[0, 0].get_ylim())
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for threshold in THRESHOLDS:
        sub = anchor[anchor["threshold"] == threshold]
        ax.plot(sub["coherence"] * 100, sub["mean_rt_correct_simulated"], color=COLORS[threshold], marker="o",
                linestyle="none", label=f"Simulated, {threshold:g} Hz")
        ax.plot(sub["coherence"] * 100, sub["mean_rt_correct_predicted"], color=COLORS[threshold],
                label=f"Reduced model, {threshold:g} Hz")
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks(*ticks)
    ax.set(title="(c) Mean correct decision time at the anchor", xlabel="Coherence (%)", ylabel="Time (ms)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    for threshold in THRESHOLDS:
        for jll, marker in ((0.25, "v"), (0.30, "^")):
            sub = div[(div["threshold"] == threshold) & np.isclose(div["Jll"], jll)]
            ax.plot(sub["coherence"] * 100, 100 * sub["rt_change_simulated"], color=COLORS[threshold], marker=marker,
                    linestyle="none", label=f"Simulated, {threshold:g} Hz, Jll {jll:.2f}")
            ax.plot(sub["coherence"] * 100, 100 * sub["rt_change_predicted"], color=COLORS[threshold],
                    linestyle="-" if jll == 0.30 else "--", linewidth=1.5,
                    label=f"Reduced model, {threshold:g} Hz, Jll {jll:.2f}")
    ax.axhline(0, color="#8a8984", linewidth=1)
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks(*ticks)
    ax.set(title="(d) RT change along the ridge, relative to the anchor", xlabel="Coherence (%)",
           ylabel="RT change (%)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    ridge, anchor = ridges(), anchor_check()
    div = divergence(ridge)
    ridge.to_csv(RESULTS / "theory_ridge.csv", index=False, float_format="%.6g")
    anchor.to_csv(RESULTS / "theory_anchor.csv", index=False, float_format="%.6g")
    div.to_csv(RESULTS / "theory_divergence.csv", index=False, float_format="%.6g")
    make_figure(ridge, anchor, div, RESULTS / "theory_ridge.png")

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("Ridges: simulated and predicted beta")
    print(ridge.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    errors = ridge.assign(**{name: (ridge[f"beta_{name}"] - ridge["beta_simulated"]).abs()
                             for name in ("iso_lambda", "iso_lambda_noise", "reduced_model")})
    print("\nLargest absolute error of each prediction, by threshold")
    print(errors.groupby("threshold")[["iso_lambda", "iso_lambda_noise", "reduced_model"]].max()
          .to_string(float_format=lambda v: f"{v:.5f}"))
    print("\nAnchor: reduced model against simulation")
    print(anchor.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nRT change relative to the anchor (%), predicted | simulated")
    for threshold in THRESHOLDS:
        sub = div[div["threshold"] == threshold]
        for column in ("rt_change_predicted", "rt_change_simulated"):
            print(f"{threshold:g} Hz, {column}")
            print((100 * sub.pivot(index="coherence", columns="Jll", values=column)).round(2).to_string())


if __name__ == "__main__":
    main()
