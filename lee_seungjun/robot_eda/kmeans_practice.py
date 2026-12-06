"""Training에서 K-means를 학습하고 Validation의 관절 상태를 할당한다."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from pca_practice import JOINTS, PCS, save_csv
from matplotlib import pyplot as plt

SEED = 42
SAMPLE_SIZE = 2000
MAX_ITER = 200
TOL = 1e-4
KS = range(2, 11)


def squared_distances(x, centers, x_squared):
    """||x-c||² = ||x||² + ||c||² - 2 x·c. 반올림으로 생긴 음수는 0으로 둔다."""
    distances = x_squared[:, None] + (centers ** 2).sum(axis=1) - 2 * (x @ centers.T)
    return np.maximum(distances, 0, out=distances)


def assign(x, centers, x_squared):
    distances = squared_distances(x, centers, x_squared)
    labels = distances.argmin(axis=1)
    return labels, distances[np.arange(len(x)), labels]


def initialize_centers(x, k, rng):
    """K-means++ 초기화. 각 점이 기존 중심에 멀수록 다음 중심으로 뽑힐 확률이 크다."""
    centers = [x[rng.integers(len(x))]]
    closest = np.full(len(x), np.inf)
    for _ in range(1, k):
        closest = np.minimum(closest, ((x - centers[-1]) ** 2).sum(axis=1))
        total = closest.sum()
        if total == 0:
            raise ValueError(f"k={k}개의 서로 다른 초기 중심을 만들 수 없습니다.")
        centers.append(x[rng.choice(len(x), p=closest / total)])
    return np.array(centers)


def fit_kmeans(x, initial):
    centers = initial.copy()
    x_squared = (x ** 2).sum(axis=1)
    k = len(centers)
    for iteration in range(1, MAX_ITER + 1):
        labels, nearest = assign(x, centers, x_squared)
        counts = np.bincount(labels, minlength=k)
        updated = np.zeros_like(centers)
        np.add.at(updated, labels, x)
        occupied = counts > 0
        updated[occupied] /= counts[occupied, None]
        # 빈 군집에는 현재 중심에서 멀리 떨어진 점으로 새 중심을 준다.
        if not occupied.all():
            farthest = np.argsort(nearest)[::-1][:(~occupied).sum()]
            updated[~occupied] = x[farthest]

        converged = np.linalg.norm(updated - centers) <= TOL and occupied.all()
        centers = updated
        if converged:
            break
    labels, nearest = assign(x, centers, x_squared)
    return centers, labels, nearest.sum(), iteration, converged


def load_split(scores_file, frames_file, scaler, training):
    scores = pd.read_csv(scores_file)
    if training:
        scores = scores.loc[scores["used_for_fit"]].reset_index(drop=True)
    frames = pd.read_csv(frames_file, usecols=["source_file", *JOINTS]).set_index("source_file")
    raw = frames.loc[scores["source_file"], JOINTS].to_numpy(dtype=float)
    z = (raw - scaler["mean"].to_numpy()) / scaler["scale"].to_numpy()
    pc = scores[PCS[:4]].to_numpy(dtype=float)
    if not np.isfinite(z).all() or not np.isfinite(pc).all():
        raise ValueError(f"군집 입력에 누락 또는 비유한 값이 있습니다: {scores_file}")
    return scores, z, pc


def sweep(train, sample):
    rows = []
    best = None
    best_score = -np.inf
    for k in KS:
        initial = initialize_centers(train, k, np.random.default_rng(SEED))
        centers, labels, inertia, iterations, converged = fit_kmeans(train, initial)
        score = silhouette_score(train[sample], labels[sample])
        rows.append((k, inertia, score, iterations, converged))
        print(f"  k={k:2d}  silhouette={score:.4f}  iterations={iterations}", flush=True)
        if score > best_score:
            best_score = score
            best = (k, initial, centers, labels, inertia)
    return pd.DataFrame(rows, columns=["k", "training_inertia", "training_sample_silhouette",
                                      "iterations", "converged"]), best


def plot_sweeps(out, sweeps, selected):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for i, (name, table) in enumerate(sweeps.items()):
        for ax, metric, title in zip(axes[i], ("training_inertia", "training_sample_silhouette"),
                                     ("Elbow · Training inertia", "Training sample silhouette")):
            ax.plot(table["k"], table[metric], marker="o")
            ax.axvline(selected[name], color="gray", linestyle="--")
            ax.set(title=f"{name} · {title}", xlabel="k", xticks=list(KS))
            ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "elbow_silhouette.png", dpi=150)
    plt.close(fig)


def plot_clusters(out, projections, train_meta, val_meta, train_sample, val_sample):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True, layout="constrained")
    cmap = plt.get_cmap("tab10")
    for i, (name, (train_labels, val_labels, centers_2d)) in enumerate(projections.items()):
        for ax, split, meta, labels, sample in zip(
            axes[i], ("Training fit", "Validation"), (train_meta, val_meta),
            (train_labels, val_labels), (train_sample, val_sample),
        ):
            coords = meta.iloc[sample]
            ax.scatter(coords["PC1"], coords["PC2"], c=labels[sample],
                       cmap=cmap, vmin=0, vmax=9, s=8, alpha=.42, linewidths=0)
            ax.scatter(centers_2d[:, 0], centers_2d[:, 1], marker="X",
                       c=cmap(np.arange(len(centers_2d))), edgecolors="black", s=85)
            for cluster, (pc1, pc2) in enumerate(centers_2d):
                ax.annotate(str(cluster), (pc1, pc2), xytext=(5, 5), textcoords="offset points")
            ax.set(title=f"{name} · {split} (k={len(centers_2d)})", xlabel="PC1", ylabel="PC2")
    fig.savefig(out / "clusters_pca_2d.png", dpi=150)
    plt.close(fig)


def run(train_csv, val_csv, pca_dir, out):
    scaler = pd.read_csv(pca_dir / "scaler.csv", index_col="joint").loc[JOINTS]
    basis_2d = pd.read_csv(pca_dir / "components.csv", index_col="joint").loc[
        JOINTS, PCS[:2]].to_numpy()
    train_meta, train_z, train_pc = load_split(pca_dir / "training_scores.csv", train_csv, scaler, True)
    val_meta, val_z, val_pc = load_split(pca_dir / "validation_scores.csv", val_csv, scaler, False)
    if set(train_meta["video_id"]) & set(val_meta["video_id"]):
        raise ValueError("Training fit과 Validation에 공통 영상 ID가 있습니다.")

    # 두 표현과 모든 k에 같은 표본 행을 사용한다. Validation은 별도의 고정 표본이다.
    rng = np.random.default_rng(SEED)
    train_sample = rng.choice(len(train_meta), min(SAMPLE_SIZE, len(train_meta)), replace=False)
    val_sample = rng.choice(len(val_meta), min(SAMPLE_SIZE, len(val_meta)), replace=False)
    sweeps, selected, projections = {}, {}, {}
    evaluations, comparisons, distributions = [], [], []
    out.mkdir(parents=True, exist_ok=False)
    for name, x_train, x_val, features in (("standardized_6d", train_z, val_z, JOINTS),
                                            ("pca_4d", train_pc, val_pc, PCS[:4])):
        print(name, flush=True)
        table, (k, initial, centers, train_labels, inertia) = sweep(x_train, train_sample)
        sweeps[name] = table
        selected[name] = k
        val_labels, val_dist = assign(x_val, centers, (x_val ** 2).sum(axis=1))
        centers_2d = ((centers - scaler["pca_center"].to_numpy()) @ basis_2d
                      if name == "standardized_6d" else centers[:, :2])
        projections[name] = (train_labels, val_labels, centers_2d)
        center_table = pd.DataFrame(centers, columns=features)
        center_table.index.name = "cluster"
        save_csv(center_table, out, f"{name}_centers.csv", index=True)
        save_csv(table, out, f"{name}_sweep.csv")

        for split, meta, labels, sample, x, sse in (
            ("Training fit", train_meta, train_labels, train_sample, x_train, inertia),
            ("Validation", val_meta, val_labels, val_sample, x_val, val_dist.sum()),
        ):
            # 행동 라벨은 중심점과 k를 모두 결정한 뒤에 평가용으로 읽는다.
            behavior = meta["behavior"]
            score = table.loc[table.k.eq(k), "training_sample_silhouette"].item() if split == "Training fit" else silhouette_score(x[sample], labels[sample])
            evaluations.append((name, split, k, len(x), sse / len(x), score,
                                adjusted_rand_score(behavior, labels),
                                normalized_mutual_info_score(behavior, labels)))
            assignments = meta[["source_file", "video_id", "behavior", "PC1", "PC2"]].copy()
            assignments["cluster"] = labels
            filename = "training" if split == "Training fit" else "validation"
            save_csv(assignments, out, f"{name}_{filename}_assignments.csv")

            counts = pd.crosstab(assignments["cluster"], behavior)
            for cluster, row in counts.iterrows():
                for label, count in row.items():
                    distributions.append((name, split, cluster, label, count, count / row.sum()))

        reference = KMeans(n_clusters=k, init=initial, n_init=1, max_iter=MAX_ITER, tol=TOL,
                           algorithm="lloyd", random_state=SEED).fit(x_train)
        comparisons.append((name, k, inertia, reference.inertia_,
                            adjusted_rand_score(train_labels, reference.labels_),
                            adjusted_rand_score(val_labels, reference.predict(x_val))))
        print(f"  selected k={k}", flush=True)

    save_csv(pd.DataFrame(evaluations, columns=["features", "split", "k", "frames",
                                               "mean_squared_center_distance", "sample_silhouette",
                                               "behavior_ari", "behavior_nmi"]), out, "evaluation.csv")
    save_csv(pd.DataFrame(distributions, columns=["features", "split", "cluster", "behavior",
                                                 "frames", "within_cluster_share"]),
             out, "cluster_behavior_distribution.csv")
    save_csv(pd.DataFrame(comparisons, columns=["features", "k", "numpy_training_inertia",
                                               "sklearn_training_inertia", "training_agreement_ari",
                                               "validation_agreement_ari"]),
             out, "sklearn_comparison.csv")
    plot_sweeps(out, sweeps, selected)
    plot_clusters(out, projections, train_meta, val_meta, train_sample, val_sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("validation_csv", type=Path)
    parser.add_argument("pca_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.training_csv, args.validation_csv, args.pca_dir, args.output)
