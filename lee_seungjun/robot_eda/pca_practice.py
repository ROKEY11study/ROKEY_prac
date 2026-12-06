"""AI Hub Training 관절값으로 PCA를 계산하고 Validation을 투영한다."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from joint_statistics import JOINTS, moments
from matplotlib import font_manager, pyplot as plt

PCS = [f"PC{i}" for i in range(1, len(JOINTS) + 1)]
FRAME_COLUMNS = ["source_file", "video_id", "behavior", *JOINTS]


def save_csv(data, out, name, index=False):
    data.to_csv(out / name, index=index, encoding="utf-8-sig")


def plot_pca(out, scores, ratio):
    korean_font = any(font.name == "Noto Sans CJK KR"
                      for font in font_manager.fontManager.ttflist)
    if korean_font:
        plt.rcParams["font.family"] = "Noto Sans CJK KR"

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(PCS, 100 * np.cumsum(ratio), marker="o")
    ax.set(xlabel="Principal components", ylabel="Cumulative explained variance (%)",
           title="Training PCA fit", ylim=(0, 105))
    ax.grid(axis="y", alpha=.3)
    fig.savefig(out / "explained_variance.png", dpi=150)
    plt.close(fig)

    # 행동 색은 두 데이터셋에서 공통이며, 그림에서만 행동별로 점을 표본 추출한다.
    label_order = scores["behavior"].value_counts().index
    palette = plt.get_cmap("tab10").colors
    colors = {label: palette[i % len(palette)] for i, label in enumerate(label_order)}
    show_sets = {
        "Training fit": scores[scores["used_for_fit"]],
        "Validation transform": scores[scores["split"].eq("Validation")].dropna(subset=PCS),
    }
    plotted = {}
    for name, subset in show_sets.items():
        plotted[name] = []
        for label in label_order:
            group = subset[subset["behavior"].eq(label)]
            if not group.empty:
                sample = group.sample(n=min(1200, len(group)), random_state=0)
                plotted[name].append((label, sample))
    limits = pd.concat(show_sets.values())[PCS[:3]].agg(["min", "max"])
    for dimensions in (2, 3):
        fig = plt.figure(figsize=(12, 6), layout="constrained")
        for i, (name, groups) in enumerate(plotted.items(), start=1):
            ax = fig.add_subplot(1, 2, i, projection="3d" if dimensions == 3 else None)
            for label, group in groups:
                display = label if korean_font else f"Behavior {label_order.get_loc(label) + 1}"
                ax.scatter(*(group[pc] for pc in PCS[:dimensions]), label=display,
                           color=colors[label], s=7, alpha=.45, linewidths=0)
            ax.set(title=f"{name} ({sum(len(group) for _, group in groups):,} plotted)",
                   xlabel=f"PC1 ({ratio[0]:.1%})", ylabel=f"PC2 ({ratio[1]:.1%})",
                   xlim=limits["PC1"], ylim=limits["PC2"])
            if dimensions == 3:
                ax.set(zlabel=f"PC3 ({ratio[2]:.1%})", zlim=limits["PC3"])
            if groups:
                ax.legend(fontsize=8)
        fig.suptitle("Behavior labels · up to 1,200 frames per behavior and panel")
        fig.savefig(out / f"pca_{dimensions}d.png", dpi=150)
        plt.close(fig)


def run(train_csv, validation_csv, out):
    train = pd.read_csv(train_csv, usecols=FRAME_COLUMNS)
    validation = pd.read_csv(validation_csv, usecols=FRAME_COLUMNS)
    datasets = {"Training": train, "Validation": validation}

    # 같은 영상의 Validation 프레임을 평가용으로 보존하기 위해
    # 그 영상에 해당하는 Training 프레임 전체를 fit에서 제외한다.
    train_ids = train["video_id"].value_counts()
    val_ids = validation["video_id"].value_counts()
    overlap = train_ids.to_frame("training_frames").join(
        val_ids.to_frame("validation_frames"), how="inner").sort_index()
    print(f"Training과 Validation의 공통 영상 ID {len(overlap):,}개", flush=True)

    fit_mask = train["video_id"].notna() & ~train["video_id"].isin(overlap.index)
    fit_mask &= np.isfinite(train[JOINTS]).all(axis=1)
    train_fit = train.loc[fit_mask, JOINTS].to_numpy(dtype=float)
    if len(train_fit) < 2:
        raise ValueError("영상 ID가 분리된 유효 Training 프레임이 두 개 이상 필요합니다.")

    # Z = (X - μ) / σ. σ는 Training에서 분모 N으로 계산한다.
    mean, centered, _, std = moments(train_fit)
    scale = np.where(std > 0, std, 1.0)
    z_fit = centered / scale

    # 공분산 C = (Z - μz)ᵀ(Z - μz)/(N-1).
    pca_center = z_fit.mean(axis=0)
    centered_z = z_fit - pca_center
    covariance = centered_z.T @ centered_z / (len(z_fit) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    components = eigenvectors[:, order]
    # 고유벡터와 그 음수는 같은 축이다. 절댓값이 최대인 계수를 양수로 고정한다.
    largest = np.abs(components).argmax(axis=0)
    components *= np.where(components[largest, np.arange(len(PCS))] < 0, -1, 1)
    if eigenvalues.sum() <= 0:
        raise ValueError("Training 관절값에 PCA로 설명할 변동이 없습니다.")
    ratio = eigenvalues / eigenvalues.sum()

    # 비교용 라이브러리도 같은 Training 행에서만 fit한다.
    reference_scaler = StandardScaler().fit(train_fit)
    reference_input = reference_scaler.transform(train_fit)
    reference_pca = PCA(svd_solver="full").fit(reference_input)
    signs = np.where((components * reference_pca.components_.T).sum(axis=0) < 0, -1, 1)
    scores_all, qa, behavior_counts = [], [], []
    comparison = {
        "explained_variance_ratio": np.max(np.abs(ratio - reference_pca.explained_variance_ratio_)),
    }
    for split, frames in datasets.items():
        x = frames[JOINTS].to_numpy(dtype=float)
        complete = np.isfinite(x).all(axis=1)
        is_training = split == "Training"
        shared_id = frames["video_id"].isin(overlap.index)
        used_for_fit = fit_mask.to_numpy() if is_training else np.zeros(len(frames), dtype=bool)
        # PC 점수 = 표준화하고 중심화한 프레임 행렬 × Training 고유벡터.
        coordinates = (x[complete] - mean) / scale - pca_center
        scores = coordinates @ components
        reference_scores = reference_pca.transform(reference_scaler.transform(x[complete])) * signs
        comparison[f"{split}_scores"] = np.max(np.abs(scores - reference_scores), initial=0)

        output = frames[["source_file", "video_id", "behavior"]].copy()
        output["behavior"] = output["behavior"].fillna("(missing)")
        output["split"] = split
        output["shared_video_id"] = shared_id
        output["used_for_fit"] = used_for_fit
        output[PCS] = np.nan
        output.loc[complete, PCS] = scores
        scores_all.append(output)

        qa.append({
            "split": split, "frames": len(frames), "videos": frames["video_id"].nunique(),
            "shared_video_frames": shared_id.sum(), "missing_video_id": frames["video_id"].isna().sum(),
            "missing_behavior": frames["behavior"].isna().sum(), "incomplete_joint_rows": (~complete).sum(),
            **{f"missing_{joint}": frames[joint].isna().sum() for joint in JOINTS},
            "fit_frames": used_for_fit.sum(),
            "fit_videos": frames.loc[used_for_fit, "video_id"].nunique(),
            "projected_frames": complete.sum(),
        })
        for behavior, count in output["behavior"].value_counts().items():
            behavior_counts.append((split, behavior, count, count / len(frames)))

    out.mkdir(parents=True, exist_ok=False)
    scores = pd.concat(scores_all, ignore_index=True)
    for split, output in zip(datasets, scores_all):
        save_csv(output, out, f"{split.lower()}_scores.csv")
    save_csv(overlap, out, "shared_video_ids.csv", index=True)
    save_csv(pd.DataFrame(qa), out, "split_summary.csv")
    save_csv(pd.DataFrame(behavior_counts, columns=["split", "behavior", "frames", "share"]),
             out, "behavior_counts.csv")
    save_csv(pd.DataFrame({"joint": JOINTS, "mean": mean, "std": std,
                           "scale": scale, "pca_center": pca_center}), out, "scaler.csv")
    save_csv(pd.DataFrame(covariance, index=pd.Index(JOINTS, name="joint"), columns=JOINTS),
             out, "covariance.csv", index=True)
    variance = pd.DataFrame({"component": PCS, "eigenvalue": eigenvalues, "ratio": ratio,
                             "cumulative_ratio": ratio.cumsum()})
    save_csv(variance, out, "explained_variance.csv")
    save_csv(pd.DataFrame(components, index=pd.Index(JOINTS, name="joint"), columns=PCS),
             out, "components.csv", index=True)
    save_csv(pd.Series(comparison, name="max_abs_difference").rename_axis("metric").reset_index(),
             out, "sklearn_comparison.csv")
    plot_pca(out, scores, ratio)
    print(f"fit {len(train_fit):,}행, PC1–PC2 {ratio[:2].sum():.2%}, PC1–PC3 {ratio[:3].sum():.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("validation_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.training_csv, args.validation_csv, args.output)
