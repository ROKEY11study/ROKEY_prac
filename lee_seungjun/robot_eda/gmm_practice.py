"""기존 PCA 4차원 점수에 7성분 GMM을 학습하고 K-means와 비교한다."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture

from kmeans_practice import SAMPLE_SIZE, SEED
from pca_practice import PCS, save_csv
from matplotlib import pyplot as plt

FEATURES = PCS[:4]
N_COMPONENTS = 7


def plot_validation(out, coordinates, gmm_labels, kmeans_labels, means, sample):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True, layout="constrained")
    cmap = plt.get_cmap("tab10")
    for ax, method, labels in zip(axes, ("GMM · posterior argmax", "K-means · nearest centroid"),
                                  (gmm_labels, kmeans_labels)):
        ax.scatter(coordinates[sample, 0], coordinates[sample, 1], c=labels[sample],
                   cmap=cmap, vmin=0, vmax=9, s=9, alpha=.55, linewidths=0)
        ax.set(title=method, xlabel="PC1", ylabel="PC2")
    axes[0].scatter(means[:, 0], means[:, 1], c=cmap(np.arange(len(means))), edgecolors="black",
                    marker="X", s=100, label="GMM mean")
    axes[0].legend()
    fig.suptitle(f"Same Validation frames (n={len(sample):,}) · fit in PC1–PC4")
    fig.savefig(out / "gmm_vs_kmeans.png", dpi=150)
    plt.close(fig)


def run(pca_dir, kmeans_dir, out):
    columns = ["source_file", "video_id", "behavior", "used_for_fit", *FEATURES]
    training = pd.read_csv(pca_dir / "training_scores.csv", usecols=columns)
    train = training.loc[training["used_for_fit"]]
    validation = pd.read_csv(pca_dir / "validation_scores.csv", usecols=columns)
    if set(train["video_id"]) & set(validation["video_id"]):
        raise ValueError("Training fit과 Validation의 영상 ID가 겹칩니다.")

    train_x = train[FEATURES].to_numpy(dtype=float)
    val_x = validation[FEATURES].to_numpy(dtype=float)
    # E-Step은 현재 파라미터에서 책임도 p(z=k|x)를 계산하고,
    # M-Step은 책임도를 가중치로 써 평균·공분산·혼합 가중치를 갱신한다.
    gmm = GaussianMixture(n_components=N_COMPONENTS, covariance_type="full",
                          random_state=42, max_iter=300).fit(train_x)
    print(f"GMM fit {len(train_x):,}행 · 반복 {gmm.n_iter_}회 · 수렴 {gmm.converged_}", flush=True)

    # 기존 K-means 실습과 같은 난수 시드와 추출 순서로 두 모델의 실루엣을 비교한다.
    rng = np.random.default_rng(SEED)
    train_sample = rng.choice(len(train), min(SAMPLE_SIZE, len(train)), replace=False)
    val_sample = rng.choice(len(validation), min(SAMPLE_SIZE, len(validation)), replace=False)

    out.mkdir(parents=True, exist_ok=False)
    evaluations = []
    action_counts = []
    validation_labels = {}
    for split, key, frames, x, sample in (
        ("Training fit", "training", train, train_x, train_sample),
        ("Validation", "validation", validation, val_x, val_sample),
    ):
        probabilities = gmm.predict_proba(x)
        gmm_labels = probabilities.argmax(axis=1)
        old = pd.read_csv(kmeans_dir / f"pca_4d_{key}_assignments.csv",
                          usecols=["source_file", "cluster"]).set_index("source_file")
        kmeans_labels = old.loc[frames["source_file"], "cluster"].to_numpy()
        # 행동 라벨은 이 시점부터 평가 지표와 사후 분포에만 사용한다.
        behavior = frames["behavior"]
        for method, labels in (("GMM", gmm_labels), ("K-means PCA 4D", kmeans_labels)):
            evaluations.append((method, split, len(x), len(sample),
                                silhouette_score(x[sample], labels[sample]),
                                adjusted_rand_score(behavior, labels),
                                normalized_mutual_info_score(behavior, labels)))

        counts = pd.crosstab(gmm_labels, behavior).rename_axis(index="cluster", columns="behavior")
        distribution = counts.stack().rename("frames").reset_index()
        distribution.insert(0, "split", split)
        distribution["within_cluster_share"] = (
            distribution["frames"] / distribution["cluster"].map(counts.sum(axis=1))
        )
        action_counts.append(distribution)

        if key == "validation":
            assignments = frames[["source_file", "video_id", "behavior", *FEATURES]].copy()
            assignments["gmm_cluster"] = gmm_labels
            assignments["kmeans_cluster"] = kmeans_labels
            assignments["max_probability"] = probabilities.max(axis=1)
            assignments[[f"prob_{i}" for i in range(N_COMPONENTS)]] = probabilities
            save_csv(assignments, out, "gmm_validation_assignments.csv")
            validation_labels = (gmm_labels, kmeans_labels)

    summary = pd.DataFrame([{
        "training_frames": len(train_x), "validation_frames": len(val_x),
        "n_components": N_COMPONENTS, "covariance_type": gmm.covariance_type,
        "random_state": gmm.random_state, "converged": gmm.converged_, "iterations": gmm.n_iter_,
        "training_aic": gmm.aic(train_x), "training_bic": gmm.bic(train_x),
    }])
    save_csv(summary, out, "gmm_fit_summary.csv")
    save_csv(pd.DataFrame(evaluations, columns=["method", "split", "frames", "silhouette_sample_frames",
                                               "sample_silhouette", "behavior_ari", "behavior_nmi"]),
             out, "gmm_kmeans_evaluation.csv")
    save_csv(pd.concat(action_counts, ignore_index=True), out, "gmm_behavior_distribution.csv")
    means = pd.DataFrame(gmm.means_, columns=FEATURES)
    means.index.name = "cluster"
    means.insert(0, "weight", gmm.weights_)
    save_csv(means, out, "gmm_means_weights.csv", index=True)
    covariance = pd.DataFrame(gmm.covariances_.reshape(-1, len(FEATURES)), columns=FEATURES)
    covariance.index = pd.MultiIndex.from_product([range(N_COMPONENTS), FEATURES],
                                                   names=["cluster", "row_feature"])
    save_csv(covariance, out, "gmm_covariances.csv", index=True)
    plot_validation(out, val_x, *validation_labels, gmm.means_, val_sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pca_dir", type=Path)
    parser.add_argument("kmeans_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.pca_dir, args.kmeans_dir, args.output)
