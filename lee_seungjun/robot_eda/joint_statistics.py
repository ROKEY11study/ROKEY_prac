"""AI Hub Validation의 6축 관절값으로 기초 통계와 표준화를 실습한다."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

JOINTS = [f"j{i}" for i in range(1, 7)]


def moments(values):
    """각 열의 평균, 중심화 행렬, 분산, 표준편차를 계산한다."""
    n = len(values)
    mean = values.sum(axis=0) / n
    centered = values - mean
    variance = (centered ** 2).sum(axis=0) / n
    return mean, centered, variance, np.sqrt(variance)


def verify(joint_data, mean, variance, std, covariance, correlation, z, z_covariance):
    """직접 계산한 결과를 라이브러리와 비교하고 오차를 남긴다."""
    scaler = StandardScaler()
    library_z = scaler.fit_transform(joint_data)
    active = std > 0
    z_mean, _, z_variance, _ = moments(z)
    checks = [
        ("mean", mean, joint_data.mean()),
        ("variance_ddof0", variance, joint_data.var(ddof=0)),
        ("std_ddof0", std, joint_data.std(ddof=0)),
        ("covariance_ddof0", covariance, joint_data.cov(ddof=0)),
        ("pearson", correlation, joint_data.corr(method="pearson")),
        ("scaler_mean", mean, scaler.mean_),
        ("scaler_variance_ddof0", variance, scaler.var_),
        ("scaler_z_scores", z, library_z),
        ("z_mean", z_mean, np.zeros(len(JOINTS))),
        ("z_variance", z_variance, active.astype(float)),
        ("z_covariance_equals_pearson", z_covariance[np.ix_(active, active)],
         correlation[np.ix_(active, active)]),
    ]
    rows = []
    for test, actual, expected in checks:
        expected = np.asarray(expected)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10,
                                   equal_nan=True, err_msg=test)
        diff = np.abs(actual - expected)
        rows.append((test, float(np.max(diff[np.isfinite(diff)], initial=0)), True))
    return pd.DataFrame(rows, columns=["check", "max_abs_error", "passed"])


def compare_angle_periods(frames):
    """가정한 한 바퀴 주기에 따라 같은 영상 내 프레임 차이를 비교한다."""
    ordered = frames.sort_values(["video_id", "timestamp"])
    dt = ordered.groupby("video_id")["timestamp"].diff().to_numpy()
    differences = ordered.groupby("video_id")[JOINTS].diff().to_numpy()
    # 시간 순서가 명확한 같은 영상 내 인접 주석 쌍만 사용한다.
    differences = differences[dt > 0]
    absolute = np.abs(differences)
    records = []
    for assumption, period in (("degrees_if_confirmed", 360.0),
                               ("radians_if_confirmed", 2 * np.pi)):
        wrapped = (differences + period / 2) % period - period / 2
        wrapped_abs = np.abs(wrapped)
        for i, joint in enumerate(JOINTS):
            raw = absolute[:, i]
            shortest = wrapped_abs[:, i]
            records.append({
                "assumption": assumption, "period_in_raw_units": period,
                "joint": joint, "adjacent_pairs": len(raw),
                "raw_median_abs_difference": np.median(raw) if len(raw) else np.nan,
                "raw_max_abs_difference": raw.max() if len(raw) else np.nan,
                "shortest_median_abs_difference": np.median(shortest) if len(raw) else np.nan,
                "absolute_difference_changed": np.count_nonzero(raw > period / 2),
            })
    return pd.DataFrame(records)


def plot_distributions(out, x, z, mean, std, scale, behavior_groups, correlation):
    korean_font = any(font.name == "Noto Sans CJK KR" for font in font_manager.fontManager.ttflist)
    if korean_font:
        plt.rcParams["font.family"] = "Noto Sans CJK KR"

    fig, axes = plt.subplots(6, 2, figsize=(11, 14), layout="constrained")
    fig.suptitle("Joint distributions before and after standardization")
    for i, joint in enumerate(JOINTS):
        raw_ax, z_ax = axes[i]
        counts, bins = np.histogram(x[:, i], bins=40)
        raw_ax.stairs(counts, bins, fill=True, alpha=.7)
        z_ax.stairs(counts, (bins - mean[i]) / scale[i], fill=True, alpha=.7, color="#ba602e")
        raw_ax.axvline(mean[i], color="#182535", linestyle="--", linewidth=1)
        z_ax.axvline(0, color="#182535", linestyle="--", linewidth=1)
        raw_ax.set(title=f"{joint}  |  mean {mean[i]:.2f}, std {std[i]:.2f}", ylabel="Frames")
        z_ax.set(title=f"{joint}  |  mean 0, std {int(std[i] > 0)}")
    axes[-1, 0].set_xlabel("Recorded joint value (unit undetermined)")
    axes[-1, 1].set_xlabel("Standardized joint value")
    fig.savefig(out / "joint_distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    fig.suptitle("Joint distributions by behavior")
    labels = [f"{behavior} ({len(values):,})" if korean_font else f"{i}. n={len(values):,}"
              for i, (behavior, values) in enumerate(behavior_groups, 1)]
    for i, (joint, ax) in enumerate(zip(JOINTS, axes.flat)):
        ax.boxplot([values[:, i] for _, values in behavior_groups], orientation="horizontal",
                   tick_labels=labels, showfliers=True,
                   flierprops={"markersize": 1.8, "alpha": .35})
        ax.set(title=joint, xlabel="Recorded joint value")
        ax.grid(axis="x", alpha=.25)
    fig.savefig(out / "behavior_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    heatmap = ax.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    for (i, j), value in np.ndenumerate(correlation):
        ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "NA",
                ha="center", va="center", color="white" if abs(value) > .65 else "black")
    ax.set(xticks=range(6), yticks=range(6), xticklabels=JOINTS, yticklabels=JOINTS,
           title="Pearson correlation")
    fig.colorbar(heatmap, ax=ax, shrink=.85)
    fig.savefig(out / "joint_correlation.png", dpi=150)
    plt.close(fig)


def analyze(source, out):
    # 수치 행렬 X는 j1~j6만 쓴다. 행동, 영상 ID, 타임스탬프는 집계용 메타데이터다.
    frames = pd.read_csv(source, usecols=[*JOINTS, "behavior", "video_id", "timestamp"])
    joint_data = frames[JOINTS]
    x = joint_data.to_numpy(dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("두 행 이상의 유한한 관절값이 필요합니다. 프레임 CSV를 확인하세요.")

    n = len(x)
    mean, centered, variance, std = moments(x)
    # (6×N) @ (N×6): 각 관절의 편차 벡터끼리 내적한다.
    covariance = centered.T @ centered / n
    std_products = std[:, None] * std[None, :]
    correlation = np.divide(covariance, std_products, out=np.full((6, 6), np.nan),
                            where=std_products > 0)

    # 표준편차 0인 열은 분모에 1을 써서 중심화 결과 0을 보존한다.
    scale = np.where(std > 0, std, 1)
    z = centered / scale
    z_mean, z_centered, z_variance, z_std = moments(z)
    z_covariance = z_centered.T @ z_centered / n
    verification = verify(joint_data, mean, variance, std, covariance, correlation,
                          z, z_covariance)

    # 기존 EDA에서 표시한 IQR 이상치는 포함한다. 그룹 요약과 그림에 같은 행을 사용한다.
    behavior = frames["behavior"].fillna("(missing)")
    behavior_groups = [(label, group[JOINTS].to_numpy(dtype=float))
                       for label, group in frames.groupby(behavior, sort=True)]
    behavior_summary = []
    for i, (label, values) in enumerate(behavior_groups, 1):
        group_mean, _, group_var, group_std = moments(values)
        q1, median, q3 = np.percentile(values, [25, 50, 75], axis=0)
        for j, joint in enumerate(JOINTS):
            behavior_summary.append((i, label, joint, len(values), group_mean[j],
                                     group_var[j], group_std[j], q1[j], median[j], q3[j]))
    class_counts = frames.groupby(behavior).agg(frames=("video_id", "size"),
                                               distinct_videos=("video_id", "nunique"))
    class_counts["frame_share_pct"] = 100 * class_counts["frames"] / n
    class_counts = class_counts.sort_values("frames", ascending=False)
    summary = pd.DataFrame({
        "n": n, "mean": mean, "variance_ddof0": variance, "std_ddof0": std,
        "min": x.min(axis=0), "max": x.max(axis=0), "z_mean": z_mean,
        "z_variance_ddof0": z_variance, "z_std_ddof0": z_std,
    }, index=pd.Index(JOINTS, name="joint"))

    out.mkdir(parents=True, exist_ok=False)
    summary.to_csv(out / "joint_summary.csv", encoding="utf-8-sig")
    for name, matrix in (("covariance", covariance), ("correlation", correlation)):
        pd.DataFrame(matrix, index=pd.Index(JOINTS, name="joint"), columns=JOINTS).to_csv(
            out / f"{name}.csv", encoding="utf-8-sig")
    pd.DataFrame(behavior_summary, columns=[
        "plot_order", "behavior", "joint", "n", "mean", "variance_ddof0", "std_ddof0",
        "q1", "median", "q3",
    ]).to_csv(out / "behavior_summary.csv", index=False, encoding="utf-8-sig")
    class_counts.to_csv(out / "behavior_counts.csv", encoding="utf-8-sig")
    verification.to_csv(out / "verification.csv", index=False, encoding="utf-8-sig")
    compare_angle_periods(frames).to_csv(out / "period_sensitivity.csv", index=False,
                                        encoding="utf-8-sig")
    plot_distributions(out, x, z, mean, std, scale, behavior_groups, correlation)
    print(f"Validation 프레임 {n:,}행, 영상 ID {frames['video_id'].nunique():,}개")
    print(f"수치 검증 {len(verification)}개 통과")
    print(f"결과 폴더 {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.frames_csv, args.output)
