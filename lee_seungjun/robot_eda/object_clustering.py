"""기존 영상 단위 분할에서 객체별 관절 자세 군집과 통합 모델을 비교한다."""

import argparse
import csv
import json
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kmeans_practice import KS, MAX_ITER, SEED, TOL
from pca_practice import JOINTS, PCS, save_csv
from matplotlib import font_manager, pyplot as plt


OBJECTS = {
    "감시카메라": "cctv", "마우스": "mouse", "계란": "egg",
    "휴대용에어펌프": "air_pump", "헤어밴드": "headband",
}
POOLED = "다섯 객체 통합"
TRAIN, TUNE, CHECK, TEST = "Training", "Validation tune", "Validation check", "Test"
KEYS = ["source_file", "video_id", "behavior"]
PCA_MSE_LIMIT = 0.05
DB_QUANTILES = (0.75, 0.90, 0.97)


def prepare_splits(eda):
    files = (eda / "training_results/frames.csv", eda / "results/frames.csv")
    manifest = pd.read_csv(eda / "model_splits/split_manifest.csv")
    if manifest[KEYS + ["split"]].isna().any().any() or manifest["source_file"].duplicated().any():
        raise ValueError("기존 분할의 식별자가 누락되었거나 원본 파일명이 중복됩니다.")
    if set(manifest["split"]) != {TRAIN, "Validation", TEST}:
        raise ValueError("기존 Training, Validation, Test 분할이 필요합니다.")
    original = manifest.groupby("split", sort=False)
    metadata = []
    for path, part in zip(files, (manifest["split"].eq(TRAIN), manifest["split"].ne(TRAIN))):
        index = pd.read_csv(path, usecols=KEYS + ["product"])
        merged = manifest.loc[part].merge(index, on=KEYS, how="left", validate="1:1", indicator=True)
        if not merged["_merge"].eq("both").all():
            raise ValueError(f"분할과 EDA 원본 키 불일치: {path}")
        metadata.append(merged.drop(columns="_merge"))
    manifest = pd.concat(metadata, ignore_index=True)
    if not set(OBJECTS).issubset(manifest.loc[manifest["split"].eq(TRAIN), "product"]):
        raise ValueError("Training에서 요청된 객체 라벨을 찾지 못했습니다.")

    val = manifest.loc[manifest["split"].eq("Validation")]
    strata = val["product"].where(val["product"].isin(OBJECTS), "기타")
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    tune, check = next(splitter.split(val, strata, groups=val["video_id"]))
    manifest["role"] = manifest["split"]
    manifest.loc[val.index[tune], "role"] = TUNE
    manifest.loc[val.index[check], "role"] = CHECK
    if manifest.groupby("video_id")["role"].nunique().gt(1).any():
        raise ValueError("분할 사이에 동일 영상 ID가 있습니다.")
    counts = original.agg(frames=("source_file", "size"), video_ids=("video_id", "nunique"))
    return files, manifest, counts.reset_index()


def read_joint_rows(files, manifest, roles):
    selected = manifest.loc[manifest["product"].isin(OBJECTS) & manifest["role"].isin(roles)]
    records = []
    for path, training in zip(files, (True, False)):
        names = set(selected.loc[selected["role"].eq(TRAIN).eq(training), "source_file"])
        if names:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                records.extend({key: row[key] for key in ["source_file", *JOINTS]}
                               for row in csv.DictReader(stream) if row["source_file"] in names)
    rows = selected.merge(pd.DataFrame(records), on="source_file", validate="1:1")
    if len(rows) != len(selected):
        raise ValueError("일부 관절 데이터를 원본 파일명으로 찾지 못했습니다.")
    numeric = rows[JOINTS].apply(pd.to_numeric, errors="coerce")
    missing = rows[JOINTS].eq("") | rows[JOINTS].isna()
    invalid = ~np.isfinite(numeric) & ~missing
    quality = []
    for (name, role), group in rows.groupby(["product", "role"], sort=False):
        for joint in JOINTS:
            quality.append((name, role, joint, int(missing.loc[group.index, joint].sum()),
                            int(invalid.loc[group.index, joint].sum())))
    rows[JOINTS] = numeric
    return rows.loc[np.isfinite(numeric).all(axis=1)].copy(), quality


def choose_pca(train, tune):
    scaler = StandardScaler().fit(train)
    train_z, tune_z = scaler.transform(train), scaler.transform(tune)
    pca = PCA(svd_solver="full").fit(train_z)
    scores = pca.transform(tune_z)
    variance = pca.explained_variance_ratio_.cumsum()
    rows = []
    for n in range(2, len(JOINTS) + 1):
        reconstructed = scores[:, :n] @ pca.components_[:n] + pca.mean_
        mse = np.square(tune_z - reconstructed).mean()
        rows.append((n, variance[n - 1], mse))
    selected = next(n for n, _, mse in rows if mse <= PCA_MSE_LIMIT)
    return scaler, pca, selected, rows


def vectors(bundle, raw, algorithm):
    standardized = bundle["scaler"].transform(raw)
    if algorithm == "K-means":
        return standardized
    return bundle["pca"].transform(standardized)[:, :bundle["n_components"]]


def fitted_model(algorithm, params, features):
    if algorithm == "K-means":
        return KMeans(**params, max_iter=MAX_ITER, tol=TOL, random_state=SEED).fit(features)
    if algorithm == "GMM":
        return GaussianMixture(**params, max_iter=300, random_state=SEED).fit(features)
    return DBSCAN(**params).fit(features)


def assign(model, features):
    if not isinstance(model, DBSCAN):
        return model.predict(features)
    if not len(model.components_):
        return np.full(len(features), -1, dtype=int)
    # 재학습 없이 Training core 중 eps 안에 있는 가장 가까운 core의 번호를 사용한다.
    distance, neighbor = NearestNeighbors(n_neighbors=1).fit(model.components_).kneighbors(features)
    labels = model.labels_[model.core_sample_indices_[neighbor.ravel()]]
    return np.where(distance.ravel() <= model.eps, labels, -1)


def internal_metrics(features, labels):
    covered = labels != -1
    count = int(covered.sum())
    clusters = len(np.unique(labels[covered]))
    silhouette = db_index = np.nan
    if 1 < clusters < count:
        silhouette = silhouette_score(features[covered], labels[covered])
        db_index = davies_bouldin_score(features[covered], labels[covered])
    return {"silhouette": silhouette, "davies_bouldin": db_index, "assigned_clusters": clusters,
            "coverage": count / len(features), "noise_ratio": 1 - count / len(features)}


def search(algorithm, train, tune, videos):
    if algorithm == "K-means":
        trials = [dict(n_clusters=k, init=init, n_init=restart)
                  for k, init, restart in product(KS, ("k-means++", "random"), (1, 10))]
        base = dict(n_clusters=3, init="k-means++", n_init=10)
    elif algorithm == "GMM":
        trials = [dict(n_components=k, covariance_type=cov, reg_covar=reg)
                  for k, cov, reg in product(range(2, 7), ("diag", "full"), (1e-6, 1e-3))]
        base = dict(n_components=3, covariance_type="full", reg_covar=1e-6)
    else:
        trials = []
        for neighbors in (5, 10, 15):
            distances, _ = NearestNeighbors(n_neighbors=neighbors).fit(train).kneighbors(train)
            for quantile in DB_QUANTILES:
                eps = float(np.quantile(distances[:, -1], quantile))
                config = dict(eps=max(eps, np.finfo(float).eps), min_samples=neighbors)
                trials.append((config, quantile))
        base = trials[1][0]

    # 안정성 진단의 재적합에도 Training 영상만 사용한다.
    subsets = []
    if algorithm == "DBSCAN":
        groups = np.unique(videos)
        for seed in (SEED + 1, SEED + 2):
            chosen = np.random.default_rng(seed).choice(groups, int(0.8 * len(groups)), replace=False)
            subsets.append(train[np.isin(videos, chosen)])
    candidates = []
    for entry in trials:
        params, quantile = entry if algorithm == "DBSCAN" else (entry, np.nan)
        started = time.perf_counter()
        model = fitted_model(algorithm, params, train)
        fit_seconds = time.perf_counter() - started
        labels = assign(model, tune)
        metrics = internal_metrics(tune, labels)
        metrics.update(params)
        metrics.update(seed=SEED, fit_seconds=fit_seconds, eps_quantile=quantile,
                       is_baseline=params == base)
        if algorithm == "K-means":
            metrics["training_inertia"] = model.inertia_
            score = metrics["silhouette"]
        elif algorithm == "GMM":
            score = model.score(tune) if model.converged_ else np.nan
            metrics.update(validation_log_likelihood=model.score(tune), converged=model.converged_,
                           training_bic=model.bic(train), training_aic=model.aic(train))
        else:
            stability = np.mean([adjusted_rand_score(labels, assign(fitted_model(algorithm, params, subset), tune))
                                 for subset in subsets])
            metrics["training_subsample_ari_on_tune"] = stability
            score = metrics["silhouette"] * metrics["coverage"] * max(stability, 0)
        metrics["selection_score"] = score
        candidates.append((params, metrics, model))
    valid = [trial for trial in candidates if np.isfinite(trial[1]["selection_score"])]
    if valid:
        best = max(valid, key=lambda trial: (trial[1]["selection_score"],
                                             -np.nan_to_num(trial[1]["davies_bouldin"], nan=np.inf)))
        status = "selected"
    else:
        best = next(trial for trial in candidates if trial[0] == base)
        status = "baseline_only_no_valid_score"
    for _, metrics, _ in candidates:
        metrics["is_selected"] = metrics is best[1]
    baseline = next(trial for trial in candidates if trial[0] == base)
    return baseline, best, status, [trial[1] for trial in candidates]


def split_frame(rows, role, scope):
    mask = rows["role"].eq(role)
    if scope != POOLED:
        mask &= rows["product"].eq(scope)
    return rows.loc[mask].reset_index(drop=True)


def evaluations(scope, bundle, rows, role, shared_scaler, target, variants):
    raw = rows[JOINTS].to_numpy(dtype=float)
    result = []
    for name, configs in bundle["models"].items():
        features = vectors(bundle, raw, name)
        for variant in variants:
            selected = configs[variant]
            model = selected["model"]
            labels = model.labels_ if role == TRAIN and isinstance(model, DBSCAN) else assign(model, features)
            metrics = internal_metrics(features, labels)
            common = internal_metrics(shared_scaler.transform(raw), labels)
            metrics.update(scope=scope, target=target, split=role, algorithm=name, variant=variant,
                           frames=len(rows), fit_seconds=selected["fit_seconds"],
                           shared_6d_silhouette=common["silhouette"],
                           shared_6d_davies_bouldin=common["davies_bouldin"])
            if isinstance(model, GaussianMixture):
                metrics["log_likelihood"] = model.score(features)
            result.append(metrics)
    return result


def summarize_clusters(scope, bundle, train, validation):
    poses, differences, assignments, behavior_rows = [], [], [], []
    train_raw = train[JOINTS].to_numpy(dtype=float)
    q1, q3 = np.quantile(train_raw, [0.25, 0.75], axis=0)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    for algorithm, configs in bundle["models"].items():
        model = configs["tuned"]["model"]
        features = vectors(bundle, train_raw, algorithm)
        labels = model.labels_ if isinstance(model, DBSCAN) else model.predict(features)
        val_features = vectors(bundle, validation[JOINTS].to_numpy(dtype=float), algorithm)
        val_labels = assign(model, val_features)
        distance = {TRAIN: np.full(len(train), np.nan), CHECK: np.full(len(validation), np.nan)}
        far = {TRAIN: np.zeros(len(train), dtype=bool), CHECK: np.zeros(len(validation), dtype=bool)}
        for label in np.unique(labels[labels >= 0]):
            members, val_members = np.flatnonzero(labels == label), np.flatnonzero(val_labels == label)
            center = (model.cluster_centers_[label] if isinstance(model, KMeans) else
                      model.means_[label] if isinstance(model, GaussianMixture) else features[members].mean(axis=0))
            raw_center = center if algorithm == "K-means" else (
                center @ bundle["pca"].components_[:len(center)] + bundle["pca"].mean_)
            raw_center = bundle["scaler"].inverse_transform(raw_center.reshape(1, -1))[0]
            train_dist = np.linalg.norm(features[members] - center, axis=1)
            val_dist = np.linalg.norm(val_features[val_members] - center, axis=1)
            representative = train.iloc[members[train_dist.argmin()]]
            cutoff = np.quantile(train_dist, 0.95)
            distance[TRAIN][members], distance[CHECK][val_members] = train_dist, val_dist
            far[TRAIN][members], far[CHECK][val_members] = train_dist > cutoff, val_dist > cutoff
            poses.append(dict(scope=scope, algorithm=algorithm, cluster=label,
                              training_frames=len(members), validation_check_frames=len(val_members),
                              representative_file=representative["source_file"],
                              representative_video=representative["video_id"],
                              representative_product=representative["product"],
                              representative_behavior=representative["behavior"],
                              representative_distance=train_dist.min(), training_distance_p95=cutoff,
                              training_mean_distance=train_dist.mean(),
                              validation_mean_distance=val_dist.mean() if len(val_dist) else np.nan,
                              **{f"center_{joint}": value for joint, value in zip(JOINTS, raw_center)},
                              **{f"representative_{joint}": representative[joint] for joint in JOINTS}))
        for role, frame, predicted in ((TRAIN, train, labels), (CHECK, validation, val_labels)):
            raw = frame[JOINTS].to_numpy(dtype=float)
            output = frame[[*KEYS, "product", *JOINTS]].assign(
                scope=scope, algorithm=algorithm, split=role, cluster=predicted,
                center_distance=distance[role], far_from_center=far[role],
                outside_training_iqr=((raw < low) | (raw > high)).any(axis=1))
            assignments.append(output)
            counts = output.groupby(["cluster", "behavior"], sort=False).size().rename("frames").reset_index()
            counts["share"] = counts["frames"] / counts.groupby("cluster")["frames"].transform("sum")
            behavior_rows.append(counts.assign(scope=scope, algorithm=algorithm, split=role))
        if algorithm == "K-means":
            variances = np.square(features - features.mean(axis=0)).sum(axis=0)
            residual = np.square(features - model.cluster_centers_[labels]).sum(axis=0)
            for joint, total, within in zip(JOINTS, variances, residual):
                differences.append((scope, joint, (total - within) / total if total else np.nan))
    return poses, differences, assignments, behavior_rows


def plot_distributions(rows, out):
    train = rows.loc[rows["role"].eq(TRAIN)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle("객체별 Training 관절 분포 · 기록값의 물리 단위 미확인")
    for ax, joint in zip(axes.flat, JOINTS):
        values = [train.loc[train["product"].eq(name), joint] for name in OBJECTS]
        ax.boxplot(values, tick_labels=list(OBJECTS), showfliers=True,
                   flierprops={"markersize": 1.5, "alpha": 0.3})
        ax.tick_params(axis="x", labelrotation=24)
        ax.set_title(joint)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(out / "joint_distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    axes.flat[-1].set_visible(False)
    fig.suptitle("객체별 Training 관절 피어슨 상관")
    for ax, name in zip(axes.flat, OBJECTS):
        matrix = train.loc[train["product"].eq(name), JOINTS].corr()
        heatmap = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(title=name, xticks=range(6), yticks=range(6), xticklabels=JOINTS, yticklabels=JOINTS)
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.6 else "black")
    fig.colorbar(heatmap, ax=list(axes.flat)[:5], shrink=0.8)
    fig.savefig(out / "joint_correlations.png", dpi=150)
    plt.close(fig)


def plot_sweep(grid, out):
    kmeans = grid.loc[grid["algorithm"].eq("K-means")]
    fig, axes = plt.subplots(6, 2, figsize=(13, 17), layout="constrained")
    for ax_pair, (scope, trials) in zip(axes, kmeans.groupby("scope", sort=False)):
        for (init, repeats), run in trials.groupby(["init", "n_init"], sort=False):
            ax_pair[0].plot(run["n_clusters"], run["training_inertia"], marker=".", label=f"{init} / {repeats:.0f}")
            ax_pair[1].plot(run["n_clusters"], run["silhouette"], marker=".", label=f"{init} / {repeats:.0f}")
        best = trials.loc[trials["is_selected"]].iloc[0]
        for ax, title in zip(ax_pair, ("Training inertia", "Validation tune silhouette")):
            ax.axvline(best["n_clusters"], color="gray", linestyle="--", linewidth=1)
            ax.set(title=f"{scope} · {title}", xticks=list(KS), xlabel="k")
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "kmeans_elbow_silhouette.png", dpi=150)
    plt.close(fig)


def plot_clusters(scope, bundle, training, validation, out):
    palette = plt.get_cmap("tab20").colors
    pcs = [bundle["pca"].transform(bundle["scaler"].transform(frame[JOINTS].to_numpy(dtype=float)))
           for frame in (training, validation)]
    limits = np.concatenate(pcs, axis=0)[:, :3]
    lo, hi = limits.min(axis=0), limits.max(axis=0)
    pad = np.maximum((hi - lo) * 0.04, 0.01)
    axis_ranges = list(zip(lo - pad, hi + pad))
    variance = bundle["pca"].explained_variance_ratio_
    for name, configs in bundle["models"].items():
        model = configs["tuned"]["model"]
        for dims in ((2, 3) if name == "K-means" else (2,)):
            fig = plt.figure(figsize=(11, 5.2), layout="constrained")
            for i, (frame, scores, role) in enumerate(zip((training, validation), pcs, (TRAIN, CHECK)), 1):
                ax = fig.add_subplot(1, 2, i, projection="3d" if dims == 3 else None)
                features = vectors(bundle, frame[JOINTS].to_numpy(dtype=float), name)
                labels = model.labels_ if role == TRAIN and isinstance(model, DBSCAN) else assign(model, features)
                for label in np.unique(labels):
                    points = scores[labels == label, :dims]
                    ax.scatter(*points.T, s=10, linewidths=0, alpha=0.65,
                               color="gray" if label == -1 else palette[label % len(palette)],
                               label="Noise" if label == -1 else f"C{label}")
                if isinstance(model, KMeans):
                    centers = bundle["pca"].transform(model.cluster_centers_)[:, :dims]
                    ax.scatter(*centers.T, c="black", marker="x", s=35, label="Training center")
                ax.set(title=f"{role} ({len(frame):,})", xlabel=f"PC1 ({variance[0]:.1%})",
                       ylabel=f"PC2 ({variance[1]:.1%})", xlim=axis_ranges[0], ylim=axis_ranges[1])
                if dims == 3:
                    ax.set(zlabel=f"PC3 ({variance[2]:.1%})", zlim=axis_ranges[2])
                if len(np.unique(labels)) <= 11:
                    ax.legend(fontsize=7, loc="best")
            fig.suptitle(f"{scope} · {name} · PCA {dims}D")
            fig.savefig(out / f"{name.lower()}_pca_{dims}d.png", dpi=155)
            plt.close(fig)


def run(eda, out):
    started = time.perf_counter()
    files, manifest, original_counts = prepare_splits(eda)
    rows, quality = read_joint_rows(files, manifest, (TRAIN, TUNE, CHECK))
    out.mkdir(parents=True, exist_ok=False)
    save_csv(original_counts, out, "original_split_counts.csv")
    save_csv(manifest.loc[manifest["split"].eq("Validation"), [*KEYS, "product", "role"]],
             out, "validation_role_manifest.csv")
    counts = (manifest.groupby(["role", "product"], dropna=False, sort=False)
              .agg(frames=("source_file", "size"), video_ids=("video_id", "nunique")).reset_index())
    save_csv(counts, out, "object_split_counts.csv")

    scopes = {POOLED: "pooled", **OBJECTS}
    if any(font.name == "Noto Sans CJK KR" for font in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["axes.unicode_minus"] = False
    bundles, search_rows, pca_rows, loadings, settings = {}, [], [], [], []
    pose_rows, joint_differences, assignments, behavior_rows = [], [], [], []
    for scope, slug in scopes.items():
        train, tune = (split_frame(rows, role, scope) for role in (TRAIN, TUNE))
        train_raw, tune_raw = (frame[JOINTS].to_numpy(dtype=float) for frame in (train, tune))
        scaler, pca, n_components, pca_grid = choose_pca(train_raw, tune_raw)
        pca_rows.extend((scope, n, variance, mse, n == n_components) for n, variance, mse in pca_grid)
        loadings.extend((scope, pc, ratio, *weights) for pc, ratio, weights in
                        zip(PCS, pca.explained_variance_ratio_, pca.components_))
        bundle = dict(scaler=scaler, pca=pca, n_components=n_components, models={}, joint_order=JOINTS,
                      joint_unit="unknown", seed=SEED, scope=scope)
        for name in ("K-means", "DBSCAN", "GMM"):
            baseline, best, status, grid = search(name, vectors(bundle, train_raw, name),
                                                  vectors(bundle, tune_raw, name), train["video_id"].to_numpy())
            search_rows.extend(dict(scope=scope, algorithm=name, **row) for row in grid)
            bundle["models"][name] = {variant: dict(params=trial[0], model=trial[2],
                                                       fit_seconds=trial[1]["fit_seconds"])
                                      for variant, trial in (("baseline", baseline), ("tuned", best))}
            settings.append(dict(scope=scope, algorithm=name, seed=SEED, status=status,
                                 params=json.dumps(best[0]), pca_components=n_components if name != "K-means" else None,
                                 fit_seconds=best[1]["fit_seconds"]))
            print(f"{scope} · {name} · {best[0]}", flush=True)
        bundles[scope] = bundle
        folder = out / slug
        folder.mkdir()
        joblib.dump(bundle, folder / "models.joblib", compress=3)
        check = split_frame(rows, CHECK, scope)
        summary = summarize_clusters(scope, bundle, train, check)
        for output, items in zip((pose_rows, joint_differences, assignments, behavior_rows), summary):
            output.extend(items)
        plot_clusters(scope, bundle, train, check, folder)

    # 확정 파라미터와 모델을 저장한 뒤 Test 관절값을 처음 읽는다.
    save_csv(pd.DataFrame(settings), out, "selected_parameters.csv")
    test, test_quality = read_joint_rows(files, manifest, (TEST,))
    shared_scaler = bundles[POOLED]["scaler"]
    evaluation_rows = []
    for scope, bundle in bundles.items():
        for role in (TRAIN, TUNE, CHECK, TEST):
            dataset = test if role == TEST else rows
            variants = ("tuned",) if role == TEST else ("baseline", "tuned")
            targets = (*OBJECTS, POOLED) if scope == POOLED and role != TRAIN else (scope,)
            for target in targets:
                frame = split_frame(dataset, role, target)
                evaluation_rows.extend(evaluations(scope, bundle, frame, role, shared_scaler, target, variants))

    stats_rows, correlations = [], []
    for (name, role), frame in rows.groupby(["product", "role"], sort=False):
        for joint in JOINTS:
            values = frame[joint]
            stats_rows.append((name, role, joint, len(values), values.mean(), values.var(ddof=0),
                               values.std(ddof=0), values.min(), values.median(), values.max()))
        correlations.extend((name, role, a, b, value) for (a, b), value in frame[JOINTS].corr().stack().items())
    grid = pd.DataFrame(search_rows)
    tables = {
        "joint_quality.csv": pd.DataFrame(quality + test_quality, columns=["product", "role", "joint", "missing", "invalid"]),
        "joint_statistics.csv": pd.DataFrame(stats_rows, columns=["product", "role", "joint", "frames", "mean", "variance", "std", "min", "median", "max"]),
        "joint_correlations.csv": pd.DataFrame(correlations, columns=["product", "role", "joint_a", "joint_b", "pearson"]),
        "pca_grid.csv": pd.DataFrame(pca_rows, columns=["scope", "n_components", "training_explained_variance", "tune_reconstruction_mse", "selected"]),
        "pca_loadings.csv": pd.DataFrame(loadings, columns=["scope", "component", "explained_variance_ratio", *JOINTS]),
        "hyperparameter_grid.csv": grid,
        "evaluation.csv": pd.DataFrame(evaluation_rows),
        "cluster_poses.csv": pd.DataFrame(pose_rows),
        "kmeans_joint_differences.csv": pd.DataFrame(joint_differences, columns=["scope", "joint", "between_cluster_variance_share"]),
        "assignments.csv": pd.concat(assignments, ignore_index=True),
        "cluster_behavior_mix.csv": pd.concat(behavior_rows, ignore_index=True),
    }
    for filename, table in tables.items():
        save_csv(table, out, filename)
    plot_distributions(rows, out)
    plot_sweep(grid, out)
    metadata = dict(seed=SEED, dbscan_stability_seeds=[SEED + 1, SEED + 2], joint_order=JOINTS,
                    joint_unit="unverified; no conversion or wrapping", pca_tune_mse_limit=PCA_MSE_LIMIT,
                    scope="five individual objects and the same five objects pooled",
                    prior_test_exposure="Original Validation, including current Test, was used in previous EDA and evaluation.",
                    trial_count=len(grid), elapsed_seconds=time.perf_counter() - started)
    (out / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(Path(__file__).resolve().parent, args.output)
