"""Behaviour and LIP firing rates of the monkeys of Steinemann et al. (2024).

Tests on real data whether firing rates narrow the range of jll that behaviour leaves
open. Each of the eight sessions has reaction-time trials at six coherences and a
population of simultaneously recorded LIP neurons whose response fields cover the
contralateral choice target.

The model is compared with each session through the simulated data sets closest to it
(no posterior estimator: see roitman_behaviour.py for why), with the decision threshold
free between 5 and 20 Hz and the non-decision time free from 0.

* Behaviour: accuracy and the mean and five quantiles of correct reaction times at each
  coherence.
* Firing rates: for each coherence, the population's rate 200 to 300 ms after motion
  onset when the motion points towards or away from its target, and its rate 100 to 50 ms
  before the saccade when its target is or is not chosen. These correspond to the
  model's early rates of the two populations and to its winner's and loser's rates at
  the decision. The 24 rates are standardised (mean 0, SD 1 across them), which removes
  any gain and offset between recorded and model rates.

The data are downloaded from Zenodo (record 13207505, CC-BY-4.0) to data/steinemann/,
which is not committed; unpacking needs ``bsdtar``.

    python experiments/steinemann_lip.py extract      # download, unpack, reduce to trial tables
    python experiments/steinemann_lip.py simulate     # about 15 minutes on 10 cores
    python experiments/steinemann_lip.py analyse
    python experiments/steinemann_lip.py posterior    # secondary check; about 30 minutes

Writes results/steinemann/sessions.csv, closest_sets.csv, synthetic_check.csv,
rate_profiles.csv and results/steinemann_lip.png.

``posterior`` repeats the comparison with a neural posterior estimator, trained on the
same simulations with a random non-decision time and rates measured as spike counts
with a random gain and offset. It writes results/steinemann/posterior_summary.csv and
posterior_predictive.csv. It is a secondary check: the estimator is only trustworthy
where the model can produce the data, which the predictive check measures.
"""
import argparse
import hashlib
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import neural_design as nd
import numpy as np
import pandas as pd
from roitman_behaviour import DISTANCE_FEATURES, closest_sets, iqr

from wwparrecdl import constants as c
from wwparrecdl.datasets import sample_prior, simulate_design_features
from wwparrecdl.features import FEATURE_NAMES, RATE_FEATURE_NAMES, summary_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "steinemann"
OUT = Path(__file__).resolve().parent / "results" / "steinemann"
URL = "https://zenodo.org/api/records/13207505/files/single%20trial_raw_data.rar/content"
MD5 = "019a04bc6e1f9112ac20b5c1421ff4d5"
BASE_SEED = 20261120

DOTS_TRIAL_TYPE = 20  # reaction-time motion discrimination
EARLY_WINDOW = (0.2, 0.3)  # s after motion onset
DECISION_WINDOW = (-0.1, -0.05)  # s relative to the saccade
MIN_RT_FOR_EARLY = 0.4  # s; keeps the early window clear of the saccade
MIN_RT = 0.1  # s

N_DRAWS = 50000
THRESHOLD_RANGE = (5.0, 20.0)
COHERENCES = [0.0, 0.032, 0.064, 0.128, 0.256, 0.512]
TRIAL_COUNTS = [125, 250, 500]
PILOT_MAX_NONDECISION = 0.35
MAX_NONDECISION = 0.2
NONDECISION = FEATURE_NAMES.index("nondecision_rate")
BANK = DATA / "bank.npz"

CLOSEST_FRACTION = 0.01
N_SYNTHETIC = 300
#: Measurement assumed for the synthetic sessions: neurons, and ranges of gain and offset (Hz).
SYNTHETIC_NEURONS, SYNTHETIC_GAIN, SYNTHETIC_OFFSET = 15, (1.0, 3.0), (0.0, 20.0)
CRITERIA = ("behaviour", "behaviour and rates")

NDT_RANGE = (0.0, 500.0)  # ms; prior of the non-decision time for the posterior estimator
N_TEST = 1000
REPLICAS = 4  # independent non-decision times and rate measurements of every simulated set
FIT_SEEDS = (0, 1)
N_POSTERIOR_SAMPLES = 4000
N_PREDICTIVE = 200
POSTERIOR_NAMES = (*c.PARAMETER_NAMES, "threshold")
IS_RT = np.array(["rt" in name for name in FEATURE_NAMES])


# ---------------------------------------------------------------------------- data

def download():
    """Fetch and unpack the archive if needed."""
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / "single_trial_raw_data.rar"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        raise RuntimeError(f"{archive} does not match the expected checksum")
    if not list(DATA.glob("*/2*_LIP.mat")):
        subprocess.run(["bsdtar", "-xf", str(archive)], cwd=DATA, check=True)


def window_rate(spikes, units, reference, window):
    """Mean rate (Hz) of the given units in a window relative to a reference time."""
    counts = [np.sum((np.atleast_1d(spikes[u]) >= reference + window[0])
                     & (np.atleast_1d(spikes[u]) < reference + window[1])) for u in units]
    return float(np.mean(counts)) / (window[1] - window[0])


def extract():
    """Reduce each session to one row per reaction-time trial."""
    import scipy.io as sio

    download()
    (DATA / "derived").mkdir(exist_ok=True)
    for path in sorted(DATA.glob("*/2*_LIP.mat")):
        trials = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["d"]
        units = np.atleast_1d(sio.loadmat(path.parent / "unitIdxLIP_Tin.mat", squeeze_me=True)["unitIdxLIP_Tin"])
        units = units.astype(int) - 1  # MATLAB indices start at 1
        rows = []
        for trial in trials:
            rt = trial.saccadeDetected - trial.dotsOn
            if trial.trialType != DOTS_TRIAL_TYPE or trial.complete != 1 or not np.isfinite(rt) or rt < MIN_RT:
                continue
            spikes = np.atleast_1d(trial.spCellPop)
            early = window_rate(spikes, units, trial.dotsOn, EARLY_WINDOW) if rt >= MIN_RT_FOR_EARLY else np.nan
            rows.append(dict(coherence=trial.coh, direction=trial.direction, choice=trial.choice,
                             correct=trial.correct, rt=rt, pulse=trial.pulseTrial, early_rate=early,
                             decision_rate=window_rate(spikes, units, trial.saccadeDetected, DECISION_WINDOW)))
        table = pd.DataFrame(rows)
        # The contralateral choice is the one these neurons fire for; motion towards it is
        # the direction paired with that choice on correct trials.
        by_choice = table.groupby("choice")["decision_rate"].mean()
        contra_choice = by_choice.idxmax()
        strong = table[(table["coherence"] >= 0.256) & (table["correct"] == 1)]
        contra_direction = strong[strong["choice"] == contra_choice]["direction"].mode().iloc[0]
        table["chose_contra"] = (table["choice"] == contra_choice).astype(int)
        table["motion_contra"] = (table["direction"] == contra_direction).astype(int)
        table.attrs = {}
        session, monkey = path.parent.name, path.name.split("_")[1]
        table.to_csv(DATA / "derived" / f"{session}_{monkey}.csv", index=False)
        print(f"{session} {monkey}: {len(table)} trials, {len(units)} contralateral-target units, "
              f"contralateral choice coded {contra_choice:g}, rates before it and before the other choice "
              f"{by_choice[contra_choice]:.1f} and {by_choice.drop(contra_choice).iloc[0]:.1f} Hz", flush=True)


# ---------------------------------------------------------------------------- simulations

def simulate(workers):
    """Bank of parameter sets with a free threshold and no non-decision time, with firing rates."""
    start = time.time()
    parameters = sample_prior(N_DRAWS, np.random.default_rng([BASE_SEED, 0]))
    parameters[:, c.PARAMETER_NAMES.index("ndt")] = 0.0
    thresholds = np.random.default_rng([BASE_SEED, 1]).uniform(*THRESHOLD_RANGE, N_DRAWS)
    pilot = simulate_design_features(parameters, [0.0], [200], threshold=thresholds, workers=workers,
                                     seeds=np.random.SeedSequence([BASE_SEED, 2]).spawn(N_DRAWS))[:, 0, 0, :]
    passed = pilot[:, NONDECISION] < PILOT_MAX_NONDECISION
    seeds = np.random.SeedSequence([BASE_SEED, 3]).spawn(N_DRAWS)
    shape = (N_DRAWS, len(COHERENCES), len(TRIAL_COUNTS))
    features = np.full((*shape, len(FEATURE_NAMES)), np.nan, np.float32)
    rates = np.full((*shape, len(RATE_FEATURE_NAMES)), np.nan, np.float32)
    features[passed], rates[passed] = simulate_design_features(
        parameters[passed], COHERENCES, TRIAL_COUNTS, threshold=thresholds[passed], workers=workers, with_rates=True,
        seeds=[seed for seed, keep in zip(seeds, passed) if keep])
    valid = passed & (features[:, 0, -1, NONDECISION] < MAX_NONDECISION)
    np.savez_compressed(BANK, parameters=parameters[valid], thresholds=thresholds[valid], features=features[valid],
                        rates=rates[valid], n_draws=N_DRAWS)
    print(f"wrote {BANK.name}: {valid.sum()} valid parameter sets ({(time.time() - start) / 60:.1f} min)", flush=True)


# ---------------------------------------------------------------------------- analysis

def observed(table):
    """Behavioural features (6, 14) and firing rates (6, 4) of a session, by coherence.

    Rates are ordered as RATE_FEATURE_NAMES: the population is the model's population 1
    when the motion points to its target, and the winner when its target is chosen.
    """
    behaviour, rates = [], []
    for coherence in COHERENCES:
        trials = table[np.isclose(table["coherence"], coherence)]
        behaviour.append(summary_features(1000 * trials["rt"].to_numpy(), trials["correct"].to_numpy().astype(int)))
        rates.append([trials[trials["motion_contra"] == 1]["early_rate"].mean(),
                      trials[trials["motion_contra"] == 0]["early_rate"].mean(),
                      trials[trials["chose_contra"] == 1]["decision_rate"].mean(),
                      trials[trials["chose_contra"] == 0]["decision_rate"].mean()])
    return np.array(behaviour), np.array(rates)


def profile(rates):
    """Rates standardised over the last two axes (coherence, kind): free of gain and offset."""
    flat = rates.reshape(*rates.shape[:-2], -1)
    return (flat - flat.mean(-1, keepdims=True)) / flat.std(-1, keepdims=True)


def level_for(n_per_coherence):
    """Index of the simulated trial count closest to a session's (in log units)."""
    return int(np.argmin(np.abs(np.log(np.array(TRIAL_COUNTS) / n_per_coherence))))


def rank(bank, level, behaviour, rate_profile, exclude=None):
    """Distances of every simulated set to an observation, and the closest sets by each criterion."""
    features = bank["features"][:, :, level, :].astype(float)
    columns = [FEATURE_NAMES.index(name) for name in DISTANCE_FEATURES]
    scale = features[:, :, columns].std(0)
    scale[scale < 1e-6] = 1.0
    d_behaviour, _, _, ndt, predicted = closest_sets(bank["parameters"], bank["thresholds"], features, behaviour,
                                                     scale, free_ndt=True)
    profiles = bank["profiles"][level]
    d_rates = np.sqrt((((profiles - rate_profile) / bank["profile_scale"][level]) ** 2).mean(1))
    n_behaviour, n_rates = scale.size - 1, profiles.shape[1]
    combined = np.sqrt((n_behaviour * d_behaviour ** 2 + n_rates * d_rates ** 2) / (n_behaviour + n_rates))
    distances = {"behaviour": d_behaviour, "behaviour and rates": combined}
    if exclude is not None:
        distances = {key: np.where(np.arange(len(value)) == exclude, np.inf, value) for key, value in distances.items()}
    n_closest = max(50, int(CLOSEST_FRACTION * len(d_behaviour)))
    closest = {key: np.argsort(value)[:n_closest] for key, value in distances.items()}
    return distances, closest, d_rates, ndt, predicted


def describe(bank, closest, ndt, prior_iqr):
    """Spread of the parameters among the closest sets."""
    jll, beta = c.PARAMETER_NAMES.index("jll"), c.PARAMETER_NAMES.index("beta")
    parameters = bank["parameters"][closest]
    row = dict(jll_iqr_ratio=iqr(parameters[:, jll]) / prior_iqr[jll],
               beta_iqr_ratio=iqr(parameters[:, beta]) / prior_iqr[beta],
               jll_beta_correlation=np.corrcoef(parameters[:, jll], parameters[:, beta])[0, 1])
    for name, values in (("jll", parameters[:, jll]), ("beta", parameters[:, beta]),
                         ("jlr", parameters[:, c.PARAMETER_NAMES.index("jlr")]), ("ndt", ndt[closest]),
                         ("threshold", bank["thresholds"][closest])):
        row[f"{name}_q25"], row[f"{name}_median"], row[f"{name}_q75"] = np.quantile(values, [0.25, 0.5, 0.75])
    return row


def load_bank():
    with np.load(BANK) as data:
        bank = {key: data[key] for key in data.files}
    rates = bank["rates"].astype(float)
    bank["profiles"] = [profile(rates[:, :, level, :]) for level in range(len(TRIAL_COUNTS))]
    bank["profile_scale"] = [profiles.std(0) for profiles in bank["profiles"]]
    return bank


def synthetic_check(bank, level, prior_iqr):
    """Apply the same analysis to simulated sessions with known parameters.

    Each synthetic session is one simulated set, given a non-decision time and rates
    measured as spike counts with a random gain and offset.
    """
    rng = np.random.default_rng([BASE_SEED, 10])
    jll = c.PARAMETER_NAMES.index("jll")
    chosen = rng.choice(len(bank["parameters"]), N_SYNTHETIC, replace=False)
    is_rt = np.array(["rt" in name for name in FEATURE_NAMES])
    n_trials = TRIAL_COUNTS[level]
    rows = []
    for index in chosen:
        behaviour = bank["features"][index, :, level, :].astype(float)
        ndt = rng.uniform(0, 300)
        behaviour[:, is_rt] = np.where(behaviour[:, is_rt] == -1, -1, behaviour[:, is_rt] + ndt / 3000)
        rates = bank["rates"][index, :, level, :].astype(float)[None]
        measured = nd.measure(rates, behaviour[None, :, NONDECISION], n_trials // 2, SYNTHETIC_NEURONS,
                              np.array([rng.uniform(*SYNTHETIC_GAIN)]), rng,
                              offset=np.array([rng.uniform(*SYNTHETIC_OFFSET)]))[0]
        _, closest, _, set_ndt, _ = rank(bank, level, behaviour, profile(measured), exclude=index)
        row = dict(true_jll=bank["parameters"][index, jll])
        for criterion in CRITERIA:
            summary = describe(bank, closest[criterion], set_ndt, prior_iqr)
            row[f"{criterion}: jll_iqr_ratio"] = summary["jll_iqr_ratio"]
            row[f"{criterion}: jll_median"] = summary["jll_median"]
        rows.append(row)
    return pd.DataFrame(rows)


def analyse():
    OUT.mkdir(parents=True, exist_ok=True)
    bank = load_bank()
    prior_iqr = iqr(bank["parameters"], axis=0)
    columns = [FEATURE_NAMES.index(name) for name in DISTANCE_FEATURES]
    print(f"{len(bank['parameters'])} valid simulated sets of {int(bank['n_draws'])}", flush=True)

    session_rows, rows, profile_rows, fits = [], [], [], {}
    for path in sorted((DATA / "derived").glob("*.csv")):
        session, monkey = path.stem.split("_")
        full = pd.read_csv(path)
        for subset, table in (("all trials", full), ("no pulse", full[full["pulse"] == 0])):
            n_per_coherence = table.groupby("coherence").size().median()
            level = level_for(n_per_coherence)
            behaviour, rates = observed(table)
            rate_profile = profile(rates)
            distances, closest, d_rates, ndt, predicted = rank(bank, level, behaviour, rate_profile)
            for criterion in CRITERIA:
                best = closest[criterion][0]
                rows.append(dict(session=session, monkey=monkey, subset=subset, criterion=criterion,
                                 n_closest=len(closest[criterion]),
                                 best_behaviour_distance=distances["behaviour"][best], best_rate_distance=d_rates[best],
                                 best_rate_profile_correlation=np.corrcoef(bank["profiles"][level][best],
                                                                           rate_profile)[0, 1],
                                 **describe(bank, closest[criterion], ndt, prior_iqr)))
            if subset == "all trials":
                session_rows.append(dict(session=session, monkey=monkey, trials=len(table),
                                         trials_per_coherence=n_per_coherence, simulated_trials=TRIAL_COUNTS[level],
                                         accuracy_6=behaviour[2, 0], accuracy_13=behaviour[3, 0],
                                         mean_rt_0=3000 * behaviour[0, 2], mean_rt_51=3000 * behaviour[5, 2],
                                         early_rate=np.nanmean(rates[:, :2]), chosen_rate=rates[:, 2].mean(),
                                         unchosen_rate=rates[:, 3].mean(),
                                         median_behaviour_distance=np.median(distances["behaviour"])))
                best = closest["behaviour and rates"][0]
                model_profile = bank["profiles"][level][best].reshape(len(COHERENCES), -1)
                for i, coherence in enumerate(COHERENCES):
                    for k, name in enumerate(RATE_FEATURE_NAMES):
                        profile_rows.append(dict(session=session, monkey=monkey, coherence=coherence, rate=name,
                                                 observed_hz=rates[i, k],
                                                 observed_standardised=rate_profile.reshape(len(COHERENCES), -1)[i, k],
                                                 best_fit_standardised=model_profile[i, k]))
                fits[session] = (behaviour[:, columns], predicted[best])

    level = TRIAL_COUNTS.index(250)
    synthetic = synthetic_check(bank, level, prior_iqr)
    sessions, results, profiles = pd.DataFrame(session_rows), pd.DataFrame(rows), pd.DataFrame(profile_rows)
    sessions.to_csv(OUT / "sessions.csv", index=False, float_format="%.4f")
    results.to_csv(OUT / "closest_sets.csv", index=False, float_format="%.5f")
    profiles.to_csv(OUT / "rate_profiles.csv", index=False, float_format="%.4f")
    synthetic.to_csv(OUT / "synthetic_check.csv", index=False, float_format="%.5f")
    make_figure(results, profiles, synthetic, fits)
    report(sessions, results, synthetic)


# ---------------------------------------------------------------------------- posterior estimator

def measured_inputs(features, rates, ndt, n_trials, rng):
    """Behaviour with a non-decision time added, and the profile of rates measured as spike counts.

    ``features`` (n, 6, 14) and ``rates`` (n, 6, 4) come from simulations without a
    non-decision time. Each rate is measured on half of the trials, as in the data.
    """
    behaviour = features.astype(float)
    shifted = behaviour[:, :, IS_RT] + ndt[:, None, None] / 3000
    behaviour[:, :, IS_RT] = np.where(behaviour[:, :, IS_RT] == -1, -1, shifted)
    n = len(behaviour)
    measured = nd.measure(rates.astype(float), behaviour[:, :, NONDECISION], n_trials // 2, SYNTHETIC_NEURONS,
                          rng.uniform(*SYNTHETIC_GAIN, n), rng, offset=rng.uniform(*SYNTHETIC_OFFSET, n))
    return behaviour.reshape(n, -1), np.nan_to_num(profile(measured))


def posterior_problem(level):
    """Training and test sets of one trial count: parameters, behaviour and rate profiles."""
    with np.load(BANK) as data:
        parameters, thresholds = data["parameters"], data["thresholds"]
        features, rates = data["features"][:, :, level, :], data["rates"][:, :, level, :]
    theta, behaviour, profiles = [], [], []
    for replica in range(REPLICAS):
        rng = np.random.default_rng([BASE_SEED, 20, level, replica])
        ndt = rng.uniform(*NDT_RANGE, len(parameters))
        drawn = np.column_stack([parameters, thresholds])
        drawn[:, c.PARAMETER_NAMES.index("ndt")] = ndt
        x_behaviour, x_profile = measured_inputs(features, rates, ndt, TRIAL_COUNTS[level], rng)
        theta.append(drawn), behaviour.append(x_behaviour), profiles.append(x_profile)
    return theta, behaviour, profiles


def posterior_bounds():
    low = [c.PRIORS[name][0] for name in c.PARAMETER_NAMES] + [THRESHOLD_RANGE[0]]
    high = [c.PRIORS[name][1] for name in c.PARAMETER_NAMES] + [THRESHOLD_RANGE[1]]
    low[c.PARAMETER_NAMES.index("ndt")], high[c.PARAMETER_NAMES.index("ndt")] = NDT_RANGE
    return np.array(low), np.array(high)


def fit_one(job):
    """Train one estimator; posterior samples for the sessions of its trial count, and held-out calibration."""
    import torch

    from wwparrecdl.inference import fit_posterior, posterior_metrics

    level, criterion, seed, observed_behaviour, observed_profiles = job
    torch.set_num_threads(1)
    theta, behaviour, profiles = posterior_problem(level)
    with_rates = criterion == "behaviour and rates"

    def inputs(x_behaviour, x_profile):
        return np.concatenate([x_behaviour, x_profile], axis=1) if with_rates else x_behaviour

    x = [inputs(a, b) for a, b in zip(behaviour, profiles)]
    low, high = posterior_bounds()
    posterior = fit_posterior(np.concatenate([t[N_TEST:] for t in theta]), np.concatenate([v[N_TEST:] for v in x]),
                              low, high, seed=BASE_SEED + 100 * level + 10 * with_rates + seed)
    metrics = posterior_metrics(posterior.sample(x[0][:N_TEST], 1000), theta[0][:N_TEST], theta[0])
    samples = posterior.sample(inputs(observed_behaviour, observed_profiles), N_POSTERIOR_SAMPLES)
    return level, criterion, seed, samples, metrics, posterior.epochs


def predictive_check(session, level, criterion, samples, behaviour, rate_profile, workers):
    """Share of a session's features inside the 95% interval of data simulated from its posterior."""
    index = sorted(p.stem for p in (DATA / "derived").glob("*.csv")).index(session)
    rng = np.random.default_rng([BASE_SEED, 30, index, CRITERIA.index(criterion)])
    draws = samples[rng.choice(len(samples), N_PREDICTIVE, replace=False)]
    seeds = np.random.SeedSequence([BASE_SEED, 31, index, CRITERIA.index(criterion)]).spawn(N_PREDICTIVE)
    without_ndt = draws[:, :len(c.PARAMETER_NAMES)].copy()
    without_ndt[:, c.PARAMETER_NAMES.index("ndt")] = 0.0
    features, rates = simulate_design_features(without_ndt, COHERENCES, [TRIAL_COUNTS[level]], threshold=draws[:, -1],
                                               workers=workers, with_rates=True, seeds=seeds)
    simulated, profiles = measured_inputs(features[:, :, 0, :], rates[:, :, 0, :],
                                          draws[:, c.PARAMETER_NAMES.index("ndt")], TRIAL_COUNTS[level], rng)
    simulated = simulated.reshape(N_PREDICTIVE, len(COHERENCES), -1)
    columns = [FEATURE_NAMES.index(name) for name in DISTANCE_FEATURES]
    inside = {"behaviour": [], "rates": []}
    for i in range(len(COHERENCES)):
        for k in columns:
            values = simulated[:, i, k][simulated[:, i, k] != -1]
            if (i, FEATURE_NAMES[k]) == (0, "accuracy") or len(values) < N_PREDICTIVE / 2:
                continue
            low, high = np.quantile(values, [0.025, 0.975])
            inside["behaviour"].append(low <= behaviour[i, k] <= high)
    low, high = np.quantile(profiles, [0.025, 0.975], axis=0)
    inside["rates"] = list((low <= rate_profile) & (rate_profile <= high))
    nondecision = simulated[:, :, NONDECISION].mean()
    return {f"{key}_inside": int(np.sum(value)) for key, value in inside.items()} | {
        f"{key}_features": len(value) for key, value in inside.items()} | {"predicted_nondecision_rate": nondecision}


def posterior(workers):
    """Posterior of every session from a neural estimator, with calibration and a predictive check."""
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(BANK) as data:
        prior_iqr = iqr(data["parameters"], axis=0)
    sessions = {}
    for path in sorted((DATA / "derived").glob("*.csv")):
        table = pd.read_csv(path)
        behaviour, rates = observed(table)
        sessions[path.stem] = (level_for(table.groupby("coherence").size().median()), behaviour, profile(rates))
    jobs = []
    for level in sorted({level for level, _, _ in sessions.values()}):
        members = [name for name, (session_level, _, _) in sessions.items() if session_level == level]
        behaviour = np.array([sessions[name][1].reshape(-1) for name in members])
        profiles = np.array([sessions[name][2] for name in members])
        jobs += [(level, criterion, seed, behaviour, profiles) for criterion in CRITERIA for seed in FIT_SEEDS]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        fits = list(pool.map(fit_one, jobs))

    jll, beta, ndt = (POSTERIOR_NAMES.index(name) for name in ("jll", "beta", "ndt"))
    rows, checks = [], []
    for level, criterion, seed, samples, metrics, epochs in fits:
        members = [name for name, (session_level, _, _) in sessions.items() if session_level == level]
        for k, name in enumerate(members):
            draws = samples[:, k, :]
            session, monkey = name.split("_")
            quartiles = np.quantile(draws, [0.25, 0.5, 0.75], axis=0)
            rows.append(dict(session=session, monkey=monkey, simulated_trials=TRIAL_COUNTS[level], criterion=criterion,
                             seed=seed, epochs=epochs, jll_iqr_ratio=iqr(draws[:, jll]) / prior_iqr[jll],
                             beta_iqr_ratio=iqr(draws[:, beta]) / prior_iqr[beta],
                             jll_beta_correlation=np.corrcoef(draws[:, jll], draws[:, beta])[0, 1],
                             jll_q25=quartiles[0, jll], jll_median=quartiles[1, jll], jll_q75=quartiles[2, jll],
                             ndt_median=quartiles[1, ndt], threshold_median=quartiles[1, -1],
                             test_jll_iqr_ratio=metrics["iqr_ratio"][jll], test_jll_r2=metrics["r2"][jll],
                             test_jll_coverage_50=metrics["coverage_50"][jll],
                             test_jll_coverage_90=metrics["coverage_90"][jll]))
            if seed == FIT_SEEDS[0]:
                checks.append(dict(session=session, monkey=monkey, criterion=criterion,
                                   **predictive_check(name, level, criterion, draws, sessions[name][1],
                                                      sessions[name][2], workers)))
    summary, checks = pd.DataFrame(rows), pd.DataFrame(checks)
    summary.to_csv(OUT / "posterior_summary.csv", index=False, float_format="%.5f")
    checks.to_csv(OUT / "posterior_predictive.csv", index=False, float_format="%.4f")
    report_posterior(summary, checks)


def report_posterior(summary, checks):
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("Held-out simulations (model true): width, accuracy and coverage of the posterior of jll")
    print(summary.groupby(["simulated_trials", "criterion", "seed"])[
        ["epochs", "test_jll_iqr_ratio", "test_jll_r2", "test_jll_coverage_50", "test_jll_coverage_90"]].first()
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nSessions: width of the posterior of jll (IQR / prior IQR), by seed")
    print(summary.pivot(index=["monkey", "session"], columns=["criterion", "seed"], values="jll_iqr_ratio")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nSessions: posterior median of jll, by seed")
    print(summary.pivot(index=["monkey", "session"], columns=["criterion", "seed"], values="jll_median")
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nSessions: other quantities (first seed)")
    first = summary[summary["seed"] == FIT_SEEDS[0]]
    print(first[["session", "monkey", "criterion", "jll_beta_correlation", "beta_iqr_ratio", "ndt_median",
                 "threshold_median"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nPosterior predictive check: features inside the 95% predictive interval")
    print(checks.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def report(sessions, results, synthetic):
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\nSessions")
    print(sessions.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    shown = ["session", "monkey", "criterion", "best_behaviour_distance", "best_rate_distance",
             "best_rate_profile_correlation", "jll_iqr_ratio", "jll_median", "beta_iqr_ratio", "jll_beta_correlation",
             "threshold_q25", "threshold_q75", "ndt_q25", "ndt_q75"]
    for subset in ("all trials", "no pulse"):
        print(f"\nClosest simulated sets, {subset}")
        print(results[results["subset"] == subset][shown].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nWidth of jll among the closest sets (IQR / prior IQR), by session")
    print(results.pivot(index=["monkey", "session"], columns=["subset", "criterion"], values="jll_iqr_ratio")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    print("\nSynthetic sessions (model true): the same analysis")
    for criterion in CRITERIA:
        ratio = synthetic[f"{criterion}: jll_iqr_ratio"]
        r2 = np.corrcoef(synthetic[f"{criterion}: jll_median"], synthetic["true_jll"])[0, 1] ** 2
        print(f"  {criterion}: jll IQR ratio median {ratio.median():.2f} (quartiles {ratio.quantile(0.25):.2f} to "
              f"{ratio.quantile(0.75):.2f}); R^2 of the closest sets' median jll against the truth {r2:.2f}")


def make_figure(results, profiles, synthetic, fits):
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
    colors = {"Mars": "#2a78d6", "Jones": "#eb6834"}
    main = results[results["subset"] == "all trials"]
    sessions = list(dict.fromkeys(main["session"]))

    ax = axes[0, 0]
    for x, criterion in enumerate(CRITERIA):
        ratio = synthetic[f"{criterion}: jll_iqr_ratio"]
        ax.bar(x, ratio.median(), width=0.5, color="#d9d8d3", zorder=0,
               label="Synthetic sessions (median)" if x == 0 else None)
    for session in sessions:
        sub = main[main["session"] == session].set_index("criterion")
        monkey = sub["monkey"].iloc[0]
        ax.plot([0, 1], [sub.loc[name, "jll_iqr_ratio"] for name in CRITERIA], color=colors[monkey], marker="o",
                linewidth=1.2)
    for monkey, color in colors.items():
        ax.plot([], [], color=color, marker="o", linewidth=1.2, label=f"Monkey {monkey[0]}: sessions")
    ax.axhline(1, color="#8a8984", linewidth=1)
    ax.set_xticks([0, 1], ["Behaviour", "Behaviour and rates"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.3)
    ax.set(title="(a) Range of Jll among the closest simulated sets", ylabel="IQR / prior IQR")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for k, session in enumerate(sessions):
        sub = main[main["session"] == session].set_index("criterion")
        monkey = sub["monkey"].iloc[0]
        for offset, criterion, fill in ((-0.15, "behaviour", "#fcfcfb"), (0.15, "behaviour and rates", colors[monkey])):
            row = sub.loc[criterion]
            ax.plot([k + offset] * 2, [row["jll_q25"], row["jll_q75"]], color=colors[monkey], linewidth=2)
            ax.plot(k + offset, row["jll_median"], marker="o", color=colors[monkey], markerfacecolor=fill)
    ax.plot([], [], marker="o", color="#52514e", markerfacecolor="#fcfcfb", linestyle="none", label="Behaviour")
    ax.plot([], [], marker="o", color="#52514e", linestyle="none", label="Behaviour and rates")
    ax.set_xticks(range(len(sessions)), [f"{main[main['session'] == s]['monkey'].iloc[0][0]}{i + 1}"
                                         for i, s in enumerate(sessions)])
    ax.set_ylim(*c.PRIORS["jll"])
    ax.set(title="(b) Jll of the closest sets, by session", xlabel="Session", ylabel="Jll (median, quartiles)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    example = profiles.groupby("session")["observed_hz"].count().index[-2]
    sub = profiles[profiles["session"] == example]
    kinds = (("early_rate_pop1", "#1baf7a", "Early, motion towards target"),
             ("early_rate_pop2", "#eda100", "Early, motion away"),
             ("winner_rate_at_decision", "#2a78d6", "Before saccade, target chosen"),
             ("loser_rate_at_decision", "#e34948", "Before saccade, target not chosen"))
    for name, color, text in kinds:
        rows = sub[sub["rate"] == name].sort_values("coherence")
        ax.plot(100 * rows["coherence"], rows["observed_standardised"], linestyle="none", marker="o", color=color,
                label=text)
        ax.plot(100 * rows["coherence"], rows["best_fit_standardised"], color=color, linewidth=1.5)
    ax.plot([], [], color="#52514e", linewidth=1.5, label="Best-fitting simulated set")
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    ax.set(title=f"(c) Firing rates, session {example} (points: data)", xlabel="Coherence (%)",
           ylabel="Rate (standardised)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="center left")

    ax = axes[1, 1]
    mean_rt = DISTANCE_FEATURES.index("mean_rt_correct")
    for session in sessions:
        monkey = main[main["session"] == session]["monkey"].iloc[0]
        data, fit = fits[session]
        ax.plot(100 * np.array(COHERENCES), 3000 * data[:, mean_rt], linestyle="none", marker="o", markersize=4,
                color=colors[monkey], alpha=0.7)
        ax.plot(100 * np.array(COHERENCES), 3000 * fit[:, mean_rt], color=colors[monkey], linewidth=1, alpha=0.7)
    ax.plot([], [], linestyle="none", marker="o", color="#52514e", label="Data, one colour per monkey")
    ax.plot([], [], color="#52514e", linewidth=1, label="Best fit to behaviour and rates")
    ax.set_xscale("symlog", linthresh=3.2)
    ax.set_xticks([0, 3.2, 6.4, 12.8, 25.6, 51.2], ["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    ax.set(title="(d) Mean correct RT, all sessions", xlabel="Coherence (%)", ylabel="RT (ms)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT.parent / "steinemann_lip.png", dpi=180, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["extract", "simulate", "analyse", "posterior"])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of threads or processes")
    args = parser.parse_args()
    if args.command == "extract":
        extract()
    elif args.command == "simulate":
        simulate(args.workers)
    elif args.command == "analyse":
        analyse()
    else:
        posterior(args.workers)


if __name__ == "__main__":
    main()
