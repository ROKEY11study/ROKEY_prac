"""기존 PCA 점수와 K-means 할당으로 DBSCAN을 실습한다."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from pca_practice import JOINTS, PCS, save_csv
from matplotlib import pyplot as plt

SAMPLE_SIZE = 10_000
SEED = 42
MIN_SAMPLES = 10
FAILURE_LABELS = ["파지 실패", "상품 이송 실패"]


def choose_eps(x):
    # x를 직접 질의하면 자기 자신도 포함한다. DBSCAN의 min_samples와 같은 기준이다.
    nn = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(x)
    distances = nn.kneighbors(x, return_distance=True)[0][:, -1]
    order = np.sort(distances)
    # 희소 구간의 굴곡을 보기 위해 상위 꼬리의 75~99백분위 구간을 사용한다.
    # 최상단 1%는 eps 선택용 직선의 끝점에서만 제외하며, fit에는 전체 표본을 사용한다.
    start = int(np.ceil(.75 * len(order))) - 1
    stop = int(np.ceil(.99 * len(order)))
    segment = order[start:stop]
    if segment[-1] <= segment[0]:
        raise ValueError("75~99백분위 k-distance 구간에서 굴곡을 정할 수 없습니다.")
    rank_fraction = np.linspace(0, 1, len(segment))
    distance_fraction = (segment - segment[0]) / (segment[-1] - segment[0])
    knee = start + np.argmax(rank_fraction - distance_fraction)
    return distances, order, start, stop, knee


def plot_k_distance(out, order, start, stop, knee):
    ranks = 100 * np.arange(1, len(order) + 1) / len(order)
    eps = order[knee]
    fig, (full, detail) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    full.plot(ranks, order)
    full.axvspan(ranks[start], ranks[stop - 1], color="steelblue", alpha=.15)
    full.set(title="All 10,000 Training frames")
    detail.plot(ranks[start:stop], order[start:stop])
    detail.plot(ranks[[start, stop - 1]], order[[start, stop - 1]], "--", color="gray",
                label="75th–99th percentile chord")
    detail.scatter(ranks[knee], eps, color="tab:red", zorder=3,
                   label=f"eps = {eps:.4f} at rank {ranks[knee]:.2f}%")
    detail.legend()
    detail.set(title="Upper-tail bend used for eps")
    for ax in (full, detail):
        ax.axhline(eps, color="tab:red", linestyle=":", linewidth=1)
        ax.set(xlabel="Sorted sample rank (%)", ylabel=f"{MIN_SAMPLES}th-neighbor distance")
    fig.savefig(out / "dbscan_k_distance.png", dpi=150)
    plt.close(fig)


def plot_clusters(out, sample):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True, layout="constrained")
    for ax, column, method in zip(axes, ("dbscan_cluster", "kmeans_cluster"), ("DBSCAN", "K-means")):
        labels = sample[column].to_numpy()
        noise = labels == -1
        grouped = sample.loc[~noise]
        ax.scatter(grouped["PC1"], grouped["PC2"], c=labels[~noise], cmap="turbo",
                   s=7, alpha=.55, linewidths=0)
        if noise.any():
            ax.scatter(sample.loc[noise, "PC1"], sample.loc[noise, "PC2"], c="#202020",
                       marker="x", s=13, alpha=.65, linewidths=.65, label=f"Noise ({noise.sum():,})")
            ax.legend(loc="best")
        ax.set(title=f"{method} · {grouped[column].nunique()} clusters", xlabel="PC1", ylabel="PC2")
    fig.suptitle("Same Training frames · clustering in 4D, displayed in PC1–PC2")
    fig.savefig(out / "dbscan_vs_kmeans.png", dpi=150)
    plt.close(fig)


def run(pca_dir, kmeans_dir, training_frames, out):
    training = pd.read_csv(pca_dir / "training_scores.csv",
                           usecols=["source_file", "video_id", "behavior", "used_for_fit", *PCS[:4]])
    eligible = training.loc[training["used_for_fit"]]
    sample = eligible.sample(n=SAMPLE_SIZE, random_state=SEED).drop(columns="used_for_fit")
    x = sample[PCS[:4]].to_numpy(dtype=float)
    distances, order, start, stop, knee = choose_eps(x)
    eps = float(order[knee])
    dbscan = DBSCAN(eps=eps, min_samples=MIN_SAMPLES, metric="euclidean").fit(x)
    sample["dbscan_cluster"] = dbscan.labels_
    sample["k_distance"] = distances
    point_type = np.where(dbscan.labels_ == -1, "noise", "border")
    point_type[dbscan.core_sample_indices_] = "core"
    sample["point_type"] = point_type

    # 여기부터 행동 라벨과 기존 K-means 결과를 사후 분석에 사용한다.
    old = pd.read_csv(kmeans_dir / "pca_4d_training_assignments.csv",
                      usecols=["source_file", "cluster"]).set_index("source_file")
    sample["kmeans_cluster"] = old.loc[sample["source_file"], "cluster"].to_numpy()
    actions = pd.crosstab(sample["dbscan_cluster"], sample["behavior"])
    shares = actions.div(actions.sum(axis=1), axis=0)
    noise = sample.loc[sample["dbscan_cluster"].eq(-1)].sort_values("k_distance", ascending=False)
    joints = pd.read_csv(training_frames, usecols=["source_file", *JOINTS]).set_index("source_file")
    noise = noise.join(joints, on="source_file")

    failure_stats = []
    for label in FAILURE_LABELS:
        total = sample["behavior"].eq(label).sum()
        flagged = noise["behavior"].eq(label).sum()
        failure_stats.append((label, total, total / len(sample), flagged,
                              flagged / len(noise) if len(noise) else np.nan,
                              flagged / total if total else np.nan))
    comparison = []
    for method, column in (("DBSCAN", "dbscan_cluster"), ("K-means PCA 4D", "kmeans_cluster")):
        clustered = sample.loc[sample[column].ne(-1), column]
        n_noise = len(sample) - len(clustered)
        comparison.append((method, len(sample), clustered.nunique(), n_noise, n_noise / len(sample),
                           clustered.value_counts().max() if len(clustered) else 0))

    out.mkdir(parents=True, exist_ok=False)
    save_csv(sample, out, "dbscan_assignments.csv")
    save_csv(noise, out, "noise_frames.csv")
    save_csv(actions, out, "dbscan_behavior_counts.csv", index=True)
    save_csv(shares, out, "dbscan_behavior_shares.csv", index=True)
    save_csv(pd.DataFrame(failure_stats, columns=["behavior", "sample_frames", "sample_share",
                                                 "noise_frames", "share_within_noise",
                                                 "noise_rate_within_behavior"]),
             out, "failure_in_noise.csv")
    save_csv(pd.DataFrame(comparison, columns=["method", "frames", "clusters", "noise_frames",
                                               "noise_share", "largest_cluster_frames"]),
             out, "dbscan_kmeans_comparison.csv")
    save_csv(pd.DataFrame([{
        "eligible_training_frames": len(eligible), "sample_seed": SEED, "sample_frames": len(sample),
        "min_samples": MIN_SAMPLES, "eps": eps, "eps_rank": int(knee + 1),
        "core_frames": int((point_type == "core").sum()), "border_frames": int((point_type == "border").sum()),
    }]), out, "dbscan_parameters.csv")
    plot_k_distance(out, order, start, stop, knee)
    plot_clusters(out, sample)
    print(f"eps={eps:.6f}, min_samples={MIN_SAMPLES}, 군집 {comparison[0][2]}개, 노이즈 {len(noise):,}행")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pca_dir", type=Path)
    parser.add_argument("kmeans_dir", type=Path)
    parser.add_argument("training_frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.pca_dir, args.kmeans_dir, args.training_frames, args.output)
