"""Compare bounded and local samplers for saved conditional posture models."""

import argparse
import hashlib
import json
import time
from datetime import datetime
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from autoencoder_practice import development, raw_values
from posture_generation import FIT_REG, JOINTS, MIN_TUNE_VIDEOS, PAIR, SAMPLES, SEEDS, draw, group_frames, w1
from posture_quality_metrics import (
    NOVELTY_TOL, compare, condition_diagnostics, geometry, outside, plot_comparison, summaries, train_bandwidth,
)
from softmax_experiment import CHECK, TEST, TRAIN, TUNE, read_frames
from pca_practice import save_csv


SCALES = (.25, .5, .75, 1., 1.25)
COVARIANCES = ("full", "tied", "diag", "spherical")
REGULARIZATION = (1e-4, 1e-3, 1e-2)
BANDWIDTHS = (.01, .03, .06, .10, .20, .35)
NEIGHBORS = (2, 4, 8, 16)
BASELINE = "original_gmm"
METHODS = ("empirical", BASELINE, "scaled_gmm", "rejection_gmm", "clipped_gmm", "kde", "knn_local", "refit_gmm")
PARAMETERS = {"scaled_gmm": SCALES, "kde": BANDWIDTHS, "knn_local": NEIGHBORS}
TIMING_REPEATS = 5


def training_reference(values):
    unique, counts = np.unique(values, axis=0, return_counts=True)
    width = min(max(NEIGHBORS), len(unique)-1)
    if width == 0:
        raise ValueError("Local sampling requires at least two distinct postures in a fitted condition.")
    neighbors = NearestNeighbors(n_neighbors=width).fit(unique).kneighbors(return_distance=False)
    return dict(values=values, unique=unique, weights=counts / counts.sum(), neighbors=neighbors,
                lower=values.min(axis=0), upper=values.max(axis=0), bandwidth=train_bandwidth(values))


def full_covariances(model):
    """Adapt the alternate covariance structures to the existing GMM sampler."""
    n, dims = model.means_.shape
    if model.covariance_type == "tied":
        covariances = np.broadcast_to(model.covariances_, (n, dims, dims))
    elif model.covariance_type == "diag":
        covariances = model.covariances_[:, :, None] * np.eye(dims)
    elif model.covariance_type == "spherical":
        covariances = model.covariances_[:, None, None] * np.eye(dims)
    else:
        covariances = model.covariances_
    # The tied estimator uses a difference of two moment matrices.
    # Accept its relative roundoff and pass the symmetric part to the sampler.
    transposed = np.swapaxes(covariances, -1, -2)
    scale = np.abs(covariances).max(axis=(-1, -2))
    asymmetry = np.abs(covariances - transposed).max(axis=(-1, -2))
    if np.any(asymmetry > 1e-12 * scale):
        raise ValueError(f"Materially asymmetric {model.covariance_type} covariance")
    covariances = (covariances + transposed) / 2
    return SimpleNamespace(n_components=n, means_=model.means_, weights_=model.weights_, covariances_=covariances)


def rejection_sample(original, lower, upper, rng):
    width = upper - lower
    if np.any(width <= 0):
        raise ValueError("The observation box must have positive volume for continuous rejection sampling.")
    # The sum of Gaussian peaks bounds the mixture everywhere.
    logdet = np.linalg.slogdet(original.covariances_)[1]
    log_ceiling = logsumexp(np.log(original.weights_) - (len(lower)*np.log(2*np.pi) + logdet)/2)
    # If even the upper bound on box mass is small, propose uniformly inside the box.
    use_box = log_ceiling + np.log(width).sum() < np.log(.10)
    remaining = SAMPLES
    accepted, rejected, proposals = [], 0, 0
    while remaining > 0:
        if proposals + remaining > 100 * SAMPLES:
            raise RuntimeError("Rejection sampling exhausted its proposal budget.")
        if use_box:
            proposed = rng.uniform(lower, upper, (remaining, len(lower)))
            keep = np.log(rng.random(remaining)) < original.score_samples(proposed) - log_ceiling
        else:
            proposed, _ = draw(original, remaining, rng)
            keep = ~outside(proposed, lower, upper).any(axis=1)
        accepted.append(proposed[keep])
        proposals += remaining
        rejected += int((~keep).sum())
        remaining -= int(keep.sum())
    return np.concatenate(accepted), rejected, proposals, "uniform_box" if use_box else "original_gmm"


def sample(method, reference, original, rng, parameter=None, refit=None):
    values, lower, upper = (reference[key] for key in ("values", "lower", "upper"))
    if method in ("empirical", "kde"):
        result = values[rng.integers(len(values), size=SAMPLES)]
        if method == "kde":
            # KDE with isotropic Gaussian kernels, sampled exactly as a uniform mixture of Training rows.
            result += rng.normal(0, float(parameter), size=result.shape)
        return result, 0, SAMPLES, None
    if method == "knn_local":
        unique, weights, neighbors = (reference[key] for key in ("unique", "weights", "neighbors"))
        anchors = rng.choice(len(unique), SAMPLES, p=weights)
        offsets = rng.integers(min(int(parameter), neighbors.shape[1]), size=SAMPLES)
        neighbors = unique[neighbors[anchors, offsets]]
        result = unique[anchors] + rng.random((SAMPLES, 1)) * (neighbors - unique[anchors])
        return result, 0, SAMPLES, None
    if method == "rejection_gmm":
        return rejection_sample(original, lower, upper, rng)
    model = full_covariances(refit) if method == "refit_gmm" else original
    result, components = draw(model, SAMPLES, rng)
    if method == "scaled_gmm" and parameter != 1:
        centers = original.means_[components]
        result = centers + np.sqrt(float(parameter)) * (result - centers)
    if method == "clipped_gmm":
        result = result.clip(lower, upper)
    return result, 0, SAMPLES, components


def trial(reference, original, observed, method, value, refit=None):
    scores = []
    diagnostics = []
    for seed in SEEDS:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 520]))
        generated, _, _, _ = sample(method, reference, original[seed], rng, value,
                                    None if refit is None else refit[seed])
        scores.append(w1(observed, generated).mean())
        if method == "scaled_gmm":
            diagnostics.append([outside(generated, reference["lower"], reference["upper"]).any(axis=1).mean(),
                                pdist(generated).mean()])
    scores = dict(tune_w1=float(np.mean(scores)))
    if diagnostics:
        scores.update(zip(("tune_outside_rate", "tune_diversity"), np.mean(diagnostics, axis=0)))
    return scores


def tune_condition(reference, original, observed, keys, legacy):
    grid = []
    options = {}
    for method, candidates in PARAMETERS.items():
        for candidate in candidates:
            if method == "knn_local" and candidate > reference["neighbors"].shape[1]:
                continue
            scores = trial(reference, original, observed, method, candidate)
            grid.append(dict(method=method, value=candidate, **scores, eligible=True))
        options[method] = min((r["tune_w1"], r["value"]) for r in grid if r["method"] == method)[1]

    original_k = original[SEEDS[0]].n_components
    base_w1 = trial(reference, original, observed, "refit_gmm", None, original)["tune_w1"]
    best = (base_w1, original_k, "full", FIT_REG)
    winner = original
    for k, covariance, reg in product(keys, COVARIANCES, REGULARIZATION):
        reused = k == original_k and covariance == "full" and reg == FIT_REG
        if reused:
            models = original
        else:
            models = {seed: GaussianMixture(n_components=k, covariance_type=covariance, reg_covar=reg,
                                            n_init=3, max_iter=300, random_state=seed).fit(reference["values"])
                      for seed in SEEDS}
        converged = all(model.converged_ for model in models.values())
        score = trial(reference, original, observed, "refit_gmm", None, models)["tune_w1"] if converged else np.nan
        grid.append(dict(method="refit_gmm", k=k, covariance=covariance, reg_covar=reg, tune_w1=score,
                         eligible=converged, reused_checkpoint=reused,
                         previous_tune_w1=legacy.get(k) if covariance == "full" and reg == FIT_REG else np.nan,
                         training_bic=np.mean([m.bic(reference["values"]) for m in models.values()])))
        config = (score, k, covariance, reg)
        if converged and config < best:
            best, winner = config, models
    _, k, covariance, reg = best
    options["structure"] = dict(k=k, covariance=covariance, reg_covar=reg)
    return grid, options, winner


def time_samples(method, model, seed, config):
    original = config["original"][seed]
    refit = config["refit"][seed]
    parameter = config["choices"].get(method)
    elapsed = []
    for _ in range(TIMING_REPEATS):
        started = time.perf_counter_ns()
        result = sample(method, model, original, np.random.default_rng(np.random.SeedSequence([seed, 202])),
                        parameter, refit)
        elapsed.append((time.perf_counter_ns() - started) / 1e6)
    return (*result, float(np.median(elapsed)))


def components_diagnostics(values, components, reference, model, scope):
    broken = outside(values, reference["lower"], reference["upper"])
    rows = []
    for c in range(model.n_components):
        mask = components == c
        members = int(mask.sum())
        hits = int(broken[mask].any(axis=1).sum())
        row = dict(**scope, component=c, mixture_weight=model.weights_[c], rows=members, outside_rows=hits,
                   outside_rate=hits/members if members else np.nan)
        for joint, n in zip(JOINTS, broken[mask].sum(axis=0)):
            row[f"{joint}_outside_rows"] = n
        rows.append(row)
    return rows


def prepare_models(train, tune, previous, grid, scaler):
    available = grid.loc[grid["view"].eq("raw6")]
    models, rows, chosen = {}, [], []
    for key, model_map in previous.items():
        source, validation = train[key], tune.get(key)
        reference = training_reference(scaler.transform(raw_values(source)))
        original = {seed: model_map["raw6", seed]["gmm"] for seed in SEEDS}
        val_videos = validation["video_id"].nunique() if validation is not None else 0
        scope = dict(zip(PAIR, key))
        config = dict(reference=reference, original=original, refit=original, choices={})
        if val_videos >= MIN_TUNE_VIDEOS:
            seen = available.loc[available["product"].eq(key[0]) & available["behavior"].eq(key[1])]
            previous_scores = seen.groupby("k")["validation_w1"].mean().to_dict()
            obs = scaler.transform(raw_values(validation))
            results, config["choices"], config["refit"] = tune_condition(reference, original, obs, sorted(previous_scores),
                                                                        previous_scores)
            rows.extend(dict(**scope, **row) for row in results)
        models[key] = config
    trials = pd.DataFrame(rows)
    pooled = {}
    for method in PARAMETERS:
        averages = trials.loc[trials["method"].eq(method)].groupby("value")["tune_w1"].agg(["mean", "count"])
        pooled[method] = float(averages.loc[averages["count"].eq(averages["count"].max()), "mean"].idxmin())
    for key, config in models.items():
        choices = config["choices"]
        source = "condition_validation_tune"
        if not choices:
            choices.update(pooled, structure=dict(k=config["original"][SEEDS[0]].n_components,
                                                  covariance="full", reg_covar=FIT_REG))
            source = "pooled_validation_tune"
        scope = dict(zip(PAIR, key))
        chosen.extend(dict(**scope, method=method, parameter=choices[method], selection=source) for method in PARAMETERS)
        chosen.append(dict(**scope, method="refit_gmm", **choices["structure"],
                           selection=source if source == "condition_validation_tune" else "previous_model"))
    return models, trials, pd.DataFrame(chosen)


def training_support(models, train, tune):
    rows = []
    for key, model in models.items():
        group = train[key]
        val = tune.get(key)
        rows.append(dict(**dict(zip(PAIR, key)), training_rows=len(group), training_videos=group["video_id"].nunique(),
                         tune_videos=val["video_id"].nunique() if val is not None else 0,
                         train_unique_rate=len(model["reference"]["unique"]) / len(group),
                         original_k=model["original"][SEEDS[0]].n_components))
    return pd.DataFrame(rows)


def evaluate(models, splits, scaler):
    records, joints, components, real_stats, samples = [], [], [], [], []
    for key, config in models.items():
        ref = config["reference"]
        scope = dict(zip(PAIR, key))
        observed = {}
        for split, groups in splits.items():
            if key not in groups:
                continue
            group = groups[key]
            real = scaler.transform(raw_values(group))
            distance = cdist(real, ref["values"]).min(axis=1)
            observed[split] = (real, group["video_id"].nunique())
            real_stats.append(dict(**scope, split=split, videos=observed[split][1], rows=len(real),
                                   observed_outside_rate=outside(real, ref["lower"], ref["upper"]).any(axis=1).mean(),
                                   observed_train_copy_rate=(distance <= NOVELTY_TOL).mean(),
                                   observed_nearest_train_mean=distance.mean()))
        for method, seed in product(METHODS, SEEDS):
            generated, rejects, proposals, membership, elapsed = time_samples(method, ref, seed, config)
            if not np.isfinite(generated).all() or len(generated) != SAMPLES:
                raise RuntimeError(f"Incomplete or non-finite sample set: {key}, {method}, {seed}")
            mode = dict(**scope, method=method, seed=seed)
            metric = geometry(generated, ref["values"], ref["lower"], ref["upper"])
            overshoot = outside(generated, ref["lower"], ref["upper"]).mean(axis=0)
            if method == BASELINE:
                components.extend(components_diagnostics(generated, membership, ref, config["original"][seed], mode))
            for split, (real, videos) in observed.items():
                scores = compare(real, generated, ref["bandwidth"], metric)
                records.append(dict(**mode, split=split, videos=videos, rows=len(real), generated_rows=SAMPLES,
                                    **scores, mmd_bandwidth=ref["bandwidth"], generation_ms=elapsed,
                                    rejected_rows=rejects, proposed_rows=proposals,
                                    rejection_proposal=membership if method == "rejection_gmm" else None,
                                    rejection_rate=rejects/proposals if method == "rejection_gmm" else np.nan))
                for joint, distance, exceed in zip(JOINTS, w1(real, generated), overshoot):
                    joints.append(dict(**mode, split=split, videos=videos, joint=joint, w1=distance, outside_rate=exceed))
            samples.append(pd.DataFrame(scaler.inverse_transform(generated), columns=JOINTS).assign(
                **mode, sample_id=np.arange(SAMPLES)))
    return dict(metrics=pd.DataFrame(records), joint_diagnostics=pd.DataFrame(joints),
                component_tails=pd.DataFrame(components), observed_reference=pd.DataFrame(real_stats)), pd.concat(samples)


def run(eda, out, resume_evaluation=False):
    begin = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat()
    prior = eda / "posture_generation_results"
    prior_bundle = prior / "conditional_models.joblib"
    prior_grid = prior / "validation_grid.csv"
    if resume_evaluation:
        if (out / "run.json").exists():
            raise FileExistsError(f"Evaluation is already complete: {out}")
    else:
        out.mkdir(parents=True, exist_ok=False)
    manifest, train, tune, check = development(eda)
    train, tune, check = map(group_frames, (train, tune, check))
    model_path = out / "quality_models.joblib"
    if resume_evaluation:
        saved = joblib.load(model_path)
        models, scaler = saved["models"], saved["scaler"]
        selected = pd.read_csv(out / "selected_parameters.csv")
        grid = pd.read_csv(out / "validation_search.csv")
    else:
        saved = joblib.load(prior_bundle)
        scaler = saved["scaler"]
        models, grid, selected = prepare_models(train, tune, saved["models"], pd.read_csv(prior_grid), scaler)
        joblib.dump(dict(models=models, scaler=scaler, samples=SAMPLES, seeds=SEEDS), model_path, compress=3)
        save_csv(selected, out, "selected_parameters.csv")
        save_csv(grid, out, "validation_search.csv")
    support = training_support(models, train, tune)
    print(f"Locked {len(models)} conditions after {len(grid)} validation configurations. Loading Test.", flush=True)

    test = group_frames(read_frames(eda / "results/frames.csv", manifest, (TEST,)))
    tables, generated = evaluate(models, {TUNE: tune, CHECK: check, TEST: test}, scaler)
    summary, conditions, uncertainty = summaries(tables["metrics"], BASELINE)
    _, _, empirical_uncertainty = summaries(tables["metrics"], "empirical")
    diagnostics, associations = condition_diagnostics(prior, conditions, support, selected)
    tables.update(summary=summary, condition_metrics=conditions,
                  paired_intervals=pd.concat((uncertainty, empirical_uncertainty), ignore_index=True),
                  condition_diagnostics=diagnostics, associations=associations)
    for name, table in tables.items():
        save_csv(table, out, f"{name}.csv")
    generated.to_csv(out / "generated_postures.csv.gz", index=False, encoding="utf-8-sig",
                     compression={"method": "gzip", "mtime": 0})
    plot_comparison(out, summary, conditions)
    paths = [prior_bundle, prior_grid, eda / "model_splits/split_manifest.csv",
             eda / "object_clustering_results/validation_role_manifest.csv"]
    config = dict(started_at=started_at, seconds=time.perf_counter()-begin, conditions=len(models),
                  generated_rows=len(generated), samples_per_method_condition_seed=SAMPLES,
                  seeds=list(SEEDS), method_count=len(METHODS), validation_configurations=len(grid),
                  gmm_grid_rows=int(grid["method"].eq("refit_gmm").sum()), benchmark_repeats=TIMING_REPEATS,
                  resumed_evaluation=resume_evaluation,
                  split_selection="Validation tune only; Test exploratory reuse",
                  versions={str(p.relative_to(eda)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume-evaluation", action="store_true", help="Use the locked models of an incomplete run.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, args.output, args.resume_evaluation)
