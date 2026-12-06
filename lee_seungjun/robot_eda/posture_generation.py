"""Generate static six-joint observations conditioned on object and behavior."""

import argparse
import hashlib
import json
import time
from datetime import datetime
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from scipy.stats import wasserstein_distance
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from autoencoder_practice import development, load_ae, raw_values
from object_clustering import OBJECTS, fitted_model
from pca_practice import JOINTS, save_csv
from softmax_error_diagnostics import configure_plots
from softmax_experiment import CHECK, SEEDS, TEST, TRAIN, TUNE, read_frames


VIEWS = ("raw6", "pca3", "ae3")
EMPIRICAL = "empirical"
OBJECT_ONLY = {view: f"object_only_{view}" for view in VIEWS}
METHODS = (*VIEWS, EMPIRICAL, *OBJECT_ONLY.values())
SAMPLES = 512
MIN_TRAIN_VIDEOS, MIN_TUNE_VIDEOS = 20, 5
COMPONENTS = (1, 2, 3, 4)
FIT_REG = 1e-3
PAIR = ["product", "behavior"]


class JointSpace:
    def __init__(self, directory):
        self.paths = {
            "scaler": directory / "scaler.joblib",
            "pca": directory / "models/pca_d3.joblib",
            "ae": directory / f"models/base_d3_s{SEEDS[0]}.pt",
            "object_models": directory / "evaluation/cluster_models.joblib",
        }
        self.scaler = joblib.load(self.paths["scaler"])
        self.pca = joblib.load(self.paths["pca"])
        self.object_models = joblib.load(self.paths["object_models"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ae, _ = load_ae(self.paths["ae"], self.device)

    @torch.inference_mode()
    def transform(self, view, standardized, inverse=False):
        if view == "raw6":
            return standardized
        if view == "pca3":
            return (self.pca.inverse_transform if inverse else self.pca.transform)(standardized)
        net = self.ae.decoder if inverse else self.ae.encoder
        values = torch.as_tensor(standardized, dtype=torch.float32, device=self.device)
        return net(values).cpu().numpy().astype(np.float64)


def draw(model, count, rng):
    """Use an explicit sampling seed without changing the fitted GMM."""
    indexes = rng.choice(model.n_components, count, p=model.weights_)
    draws = np.empty((count, model.means_.shape[1]))
    for component, (mean, cov) in enumerate(zip(model.means_, model.covariances_)):
        mask = indexes == component
        # Legacy float32 covariances can be asymmetric by a few ULPs.
        matrix = cov.astype(np.float64)
        tolerance = 8 * np.finfo(cov.dtype).eps * np.abs(matrix).max()
        if np.abs(matrix - matrix.T).max() > tolerance:
            raise ValueError(f"Unexpected asymmetry in GMM covariance component {component}")
        root = np.linalg.cholesky((matrix + matrix.T) / 2)
        draws[mask] = rng.standard_normal((mask.sum(), len(mean))) @ root.T + mean
    return draws, indexes


def w1(observed, generated):
    return np.array([wasserstein_distance(x, y) for x, y in zip(observed.T, generated.T)])


def correlation(values):
    centered = values - values.mean(axis=0)
    cross = centered.T @ centered
    scale = np.sqrt(np.outer(cross.diagonal(), cross.diagonal()))
    return np.divide(cross, scale, out=np.full_like(cross, np.nan), where=scale > 0)


def fit_condition(train, tune, key, space):
    scope = dict(zip(PAIR, key))
    source = space.scaler.transform(raw_values(train))
    heldout = space.scaler.transform(raw_values(tune)) if len(tune) else None
    tune_videos = tune["video_id"].nunique()
    allowed = [k for k in COMPONENTS if train["video_id"].nunique() >= 10 * k]
    if tune_videos < MIN_TUNE_VIDEOS:
        allowed = [1]
    selected, trials, poses = {}, [], []
    for view in VIEWS:
        latent = space.transform(view, source)
        candidates = {}
        for k in allowed:
            scores = []
            models = {}
            for seed in SEEDS:
                model = GaussianMixture(n_components=k, covariance_type="full", reg_covar=FIT_REG,
                                        n_init=3, max_iter=300, random_state=seed).fit(latent)
                models[seed] = model
                # A weak validation cell defaults to one component.
                if tune_videos >= MIN_TUNE_VIDEOS:
                    samples, _ = draw(model, SAMPLES, np.random.default_rng(seed + 101))
                    score = w1(heldout, space.transform(view, samples, inverse=True)).mean()
                else:
                    score = np.nan
                scores.append(score)
                trials.append(dict(**scope, view=view, k=k, seed=seed, validation_w1=score,
                                   training_bic=model.bic(latent), converged=model.converged_,
                                   tune_videos=tune_videos, selected=False))
            if all(model.converged_ for model in models.values()):
                candidates[k] = (float(np.mean(scores)) if tune_videos >= MIN_TUNE_VIDEOS else 0.0, models)
        if not candidates:
            raise RuntimeError(f"No converged GMM for {key!r} in {view}")
        k = min(candidates, key=lambda n: (candidates[n][0], n))
        for trial in trials:
            if trial["view"] == view:
                trial["selected"] = trial["k"] == k
        kmeans = fitted_model("K-means", dict(n_clusters=k, n_init=10), latent)
        for seed, gmm in candidates[k][1].items():
            selected[view, seed] = {"gmm": gmm, "kmeans": kmeans, "k": k}
            fits = [("GMM", gmm, gmm.means_)]
            if seed == SEEDS[0]:
                fits.append(("K-means", kmeans, kmeans.cluster_centers_))
            for name, model, centers in fits:
                labels = model.predict(latent)
                decoded = space.scaler.inverse_transform(space.transform(view, centers, inverse=True))
                for component in range(k):
                    members = np.flatnonzero(labels == component)
                    if not members.size:
                        continue
                    closest = members[np.argmin(np.linalg.norm(latent[members] - centers[component], axis=1))]
                    poses.append(dict(**scope, view=view, seed=seed, algorithm=name, component=component,
                                      rows=len(members), source_file=train.iloc[closest]["source_file"],
                                      **dict(zip(JOINTS, raw_values(train.iloc[[closest]])[0])),
                                      **{f"center_{joint}": val for joint, val in zip(JOINTS, decoded[component])}))
    return selected, trials, poses


def group_frames(frame):
    return {key: group for key, group in frame.loc[frame["product"].isin(OBJECTS)].groupby(PAIR)}


def generate(groups, models, space):
    rows, draws = [], {}
    for key, selected in models.items():
        observed = space.scaler.transform(raw_values(groups[key]))
        for method, seed in product(METHODS, SEEDS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 202]))
            if method == EMPIRICAL:
                sample = observed[rng.integers(len(observed), size=SAMPLES)]
                component = np.full(SAMPLES, -1)
            elif method.startswith("object_only_"):
                view = method.removeprefix("object_only_")
                prior_view = "raw" if view == "raw6" else view
                scaler, gmm = space.object_models[key[0], prior_view, "GMM"]
                latent, component = draw(gmm, SAMPLES, rng)
                sample = space.transform(view, scaler.inverse_transform(latent), inverse=True)
            else:
                latent, component = draw(selected[method, seed]["gmm"], SAMPLES, rng)
                sample = space.transform(method, latent, inverse=True)
            if not np.isfinite(sample).all():
                raise FloatingPointError(f"Non-finite generated sample in {key!r}/{method}")
            draws[key, method, seed] = sample
            source_units = space.scaler.inverse_transform(sample)
            rows.append(pd.DataFrame(source_units, columns=JOINTS).assign(
                product=key[0], behavior=key[1], method=method, seed=seed, component=component,
                sample_id=np.arange(SAMPLES)))
    return draws, pd.concat(rows, ignore_index=True)


def evaluate(tables, split, groups, training, draws, space):
    indices = np.triu_indices(len(JOINTS), 1)
    for key, group in groups.items():
        if (key, "raw6", SEEDS[0]) not in draws:
            continue
        real = space.scaler.transform(raw_values(group))
        train = space.scaler.transform(raw_values(training[key]))
        actual_cor = correlation(real)
        methods = {(method, seed): draws[key, method, seed] for method, seed in product(METHODS, SEEDS)}
        for view in ("pca3", "ae3"):
            methods[f"{view}_roundtrip", SEEDS[0]] = space.transform(view, space.transform(view, real), inverse=True)
        for (view, seed), synthetic in methods.items():
            scope = dict(split=split, method=view, seed=seed, **dict(zip(PAIR, key)))
            distances = w1(real, synthetic)
            simulated_cor = correlation(synthetic)
            errors = np.abs(actual_cor[indices] - simulated_cor[indices])
            valid = np.isfinite(errors)
            outside = (synthetic < train.min(axis=0)) | (synthetic > train.max(axis=0))
            common = dict(**scope, rows=len(real), videos=group["video_id"].nunique())
            tables["metrics"].append(dict(**common, mean_wasserstein=distances.mean(),
                                          correlation_mae=errors[valid].mean() if valid.any() else np.nan,
                                          valid_correlations=int(valid.sum()), outside_any_training_range=outside.any(axis=1).mean()))
            raw_sim = space.scaler.inverse_transform(synthetic)
            raw_real = raw_values(group)
            for i, joint in enumerate(JOINTS):
                r, g = raw_real[:, i], raw_sim[:, i]
                r05, r50, r95 = np.quantile(r, [.05, .5, .95])
                g05, g50, g95 = np.quantile(g, [.05, .5, .95])
                tables["joint_distributions"].append(dict(**common, joint=joint, wasserstein=distances[i],
                    real_mean=r.mean(), generated_mean=g.mean(), real_std=r.std(), generated_std=g.std(),
                    real_p05=r05, real_median=r50, real_p95=r95, generated_p05=g05, generated_median=g50,
                    generated_p95=g95, generated_outside_training_range=outside[:, i].mean()))
            for i, j in zip(*indices):
                tables["correlations"].append(dict(**common, joint_a=JOINTS[i], joint_b=JOINTS[j],
                    real_r=actual_cor[i, j], generated_r=simulated_cor[i, j]))


def compare_kmeans(tables, split, groups, models, space):
    rows = []
    for key, selected in models.items():
        group = groups.get(key)
        if group is None:
            continue
        observed = space.scaler.transform(raw_values(group))
        for view in VIEWS:
            prior_view = "raw" if view == "raw6" else view
            prior_scale, prior_fit = space.object_models[key[0], prior_view, "K-means"]
            current_fit = selected[view, SEEDS[0]]["kmeans"]
            for condition, centers in (
                ("object_only", prior_scale.inverse_transform(prior_fit.cluster_centers_)),
                ("object_behavior", current_fit.cluster_centers_),
            ):
                centers = space.transform(view, centers, inverse=True)
                distance = np.linalg.norm(observed[:, None, :] - centers[None, :, :], axis=2)
                rows.append(dict(split=split, view=view, conditioning=condition,
                                 **dict(zip(PAIR, key)), centers=len(centers), rows=len(group),
                                 videos=group["video_id"].nunique(), raw6_mean_distance=distance.min(axis=1).mean()))
    tables["kmeans_comparison"].extend(rows)


def summarize(metrics, tables):
    eligible = metrics.loc[metrics["videos"].ge(MIN_TUNE_VIDEOS)]
    measures = ["mean_wasserstein", "correlation_mae", "outside_any_training_range"]
    by_condition = eligible.groupby(["split", "method", *PAIR])[measures].mean().reset_index()
    groups = by_condition.groupby(["split", "method"])
    summary = groups[measures].mean().join(groups.size().rename("conditions")).reset_index()
    rng = np.random.default_rng(SEEDS[0] + 808)
    intervals = []
    for split, group in by_condition.groupby("split"):
        paired = group.pivot(index=PAIR, columns="method", values="mean_wasserstein")
        samples = rng.integers(0, len(paired), (1000, len(paired)))
        for method in VIEWS:
            difference = (paired[method] - paired[EMPIRICAL]).to_numpy()
            low, high = np.quantile(difference[samples].mean(axis=1), [.025, .975])
            intervals.append(dict(split=split, method=method, conditions=len(paired),
                                  mean_difference=difference.mean(), ci_low=low, ci_high=high))
    tables["paired_condition_intervals"] = pd.DataFrame(intervals)
    return summary, by_condition


def plot(out, summary, test_groups, draws, space):
    configure_plots()
    primary = summary.loc[summary["method"].isin((*VIEWS, EMPIRICAL))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("mean_wasserstein", "correlation_mae"), ("Marginal Wasserstein", "Joint correlation MAE")):
        primary.pivot(index="method", columns="split", values=metric).reindex([EMPIRICAL, *VIEWS]).plot.bar(ax=ax, rot=0)
        ax.set(title=title, xlabel="", ylabel="Lower is better")
        ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "method_comparison.png", dpi=150)
    plt.close(fig)

    keys = [(p, "상품 파지") for p in OBJECTS]
    fig, axes = plt.subplots(len(keys), len(JOINTS), figsize=(16, 10), layout="constrained")
    for i, key in enumerate(keys):
        observed = raw_values(test_groups[key])
        for j, joint in enumerate(JOINTS):
            ax = axes[i, j]
            for label in ("observed", *VIEWS):
                if label == "observed":
                    values = observed[:, j]
                else:
                    both = np.concatenate([draws[key, label, seed] for seed in SEEDS])
                    values = space.scaler.inverse_transform(both)[:, j]
                ax.ecdf(values, label=label)
            if i == 0:
                ax.set_title(joint)
            if j == 0:
                ax.set_ylabel(key[0])
            ax.set_ylim(-.02, 1.02)
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Grasp behavior · Test empirical cumulative distributions")
    fig.savefig(out / "grasp_joint_distributions.png", dpi=150)
    plt.close(fig)

    key = ("계란", "상품 파지")
    observed = raw_values(test_groups[key])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained")
    for ax, label in zip(axes, ("observed", *VIEWS)):
        if label == "observed":
            matrix = correlation(observed)
        else:
            matrix = np.mean([correlation(draws[key, label, seed]) for seed in SEEDS], axis=0)
        heatmap = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set(xticks=range(6), xticklabels=JOINTS, yticks=range(6), yticklabels=JOINTS, title=label)
    fig.colorbar(heatmap, ax=axes, label="Pearson r", shrink=.8)
    fig.suptitle("Egg · Grasp behavior · Test joint correlations")
    fig.savefig(out / "grasp_joint_correlations.png", dpi=150)
    plt.close(fig)


def run(eda, out):
    started = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat()
    out.mkdir(parents=True, exist_ok=False)
    manifest, train, tune, check = development(eda)
    train_groups, tune_groups, check_groups = map(group_frames, (train, tune, check))
    labels = sorted(train["behavior"].unique())
    conditions = list(product(OBJECTS, labels))
    space = JointSpace(eda / "autoencoder_results")
    counts, trials, poses, models = [], [], [], {}
    for key in conditions:
        part = train_groups.get(key, train.iloc[:0])
        val = tune_groups.get(key, tune.iloc[:0])
        n_videos = part["video_id"].nunique()
        row = dict(zip(PAIR, key))
        row["selection"] = ("insufficient_training" if n_videos < MIN_TRAIN_VIDEOS else
                            "fixed_one_component" if val["video_id"].nunique() < MIN_TUNE_VIDEOS else "validation_w1")
        if row["selection"] != "insufficient_training":
            models[key], grid, representatives = fit_condition(part, val, key, space)
            trials.extend(grid)
            poses.extend(representatives)
        counts.append(row)

    fingerprints = {name: {"filename": str(path.relative_to(eda)),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for name, path in space.paths.items()}
    joblib.dump(dict(models=models, encoders=fingerprints, scaler=space.scaler, pca=space.pca),
                out / "conditional_models.joblib", compress=3)
    save_csv(pd.DataFrame(trials), out, "validation_grid.csv")
    save_csv(pd.DataFrame(poses), out, "cluster_poses.csv")
    draws, synthetic = generate(train_groups, models, space)
    synthetic.to_csv(out / "generated_postures.csv.gz", index=False, encoding="utf-8-sig",
                     compression={"method": "gzip", "mtime": 0})
    print(f"Locked {len(models)} conditions and generated {len(synthetic)} rows before loading Test.", flush=True)

    test = read_frames(eda / "results/frames.csv", manifest, (TEST,))
    test_groups = group_frames(test)
    splits = {TRAIN: train_groups, TUNE: tune_groups, CHECK: check_groups, TEST: test_groups}
    for row, key in zip(counts, conditions):
        for role, groups in splits.items():
            group = groups.get(key)
            row[f"{role}_rows"] = len(group) if group is not None else 0
            row[f"{role}_videos"] = group["video_id"].nunique() if group is not None else 0
    save_csv(pd.DataFrame(counts), out, "condition_support.csv")
    tables = {name: [] for name in ("metrics", "joint_distributions", "correlations", "kmeans_comparison")}
    for role in (TUNE, CHECK, TEST):
        evaluate(tables, role, splits[role], train_groups, draws, space)
        compare_kmeans(tables, role, splits[role], models, space)
    tables = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    summary, paired = summarize(tables["metrics"], tables)
    tables.update(summary=summary, condition_metrics=paired)
    for name, table in tables.items():
        save_csv(table, out, f"{name}.csv")
    plot(out, summary, test_groups, draws, space)
    config = dict(started_at=started_at, seconds=time.perf_counter()-started, seed=list(SEEDS),
                  trained_conditions=len(models), generated_rows=len(synthetic), sampled_per_condition_seed=SAMPLES,
                  encoder_device=str(space.device), encoders=fingerprints, gmm_fitting_device="cpu",
                  min_train_videos=MIN_TRAIN_VIDEOS, min_tune_videos=MIN_TUNE_VIDEOS,
                  test_status="exploratory reuse; model locked before evaluation",
                  split_manifest_sha256=hashlib.sha256((eda / "model_splits/split_manifest.csv").read_bytes()).hexdigest(),
                  role_manifest_sha256=hashlib.sha256((eda / "object_clustering_results/validation_role_manifest.csv").read_bytes()).hexdigest())
    (out / "run.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, args.output)
