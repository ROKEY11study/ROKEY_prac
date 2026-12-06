"""기존 Training을 유지하고 공식 Validation을 영상 ID 단위로 나눈다."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from pca_practice import save_csv

KEYS = ["source_file", "video_id", "behavior"]
FAILURE_LABELS = ["파지 실패", "상품 이송 실패"]


def failure_distribution(manifest):
    # 중간 단계도 포함되므로 실패 라벨이 없는 행은 성공으로 분류하지 않는다.
    outcome = manifest["behavior"].isin(FAILURE_LABELS).map(
        {True: "실패 라벨 있음", False: "실패 라벨 없음"}
    )
    counts = manifest.groupby(["split", outcome.rename("outcome")], sort=False).size()
    distribution = counts.rename("frames").reset_index()
    distribution["share"] = distribution["frames"] / distribution["split"].map(
        manifest["split"].value_counts()
    )
    return distribution


def create_splits(pca_dir, out):
    prior_train = pd.read_csv(pca_dir / "training_scores.csv", usecols=[*KEYS, "used_for_fit"])
    train = prior_train.loc[prior_train["used_for_fit"], KEYS]
    official_val = pd.read_csv(pca_dir / "validation_scores.csv", usecols=KEYS)
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    # 첫 번째 반환 쌍의 왼쪽 인덱스를 Validation, 오른쪽을 Test로 고정한다.
    val_indices, test_indices = next(splitter.split(official_val, official_val["behavior"],
                                                   groups=official_val["video_id"]))
    splits = {
        "Training": train,
        "Validation": official_val.iloc[val_indices],
        "Test": official_val.iloc[test_indices],
    }
    manifest = pd.concat([frames.assign(split=name) for name, frames in splits.items()],
                         ignore_index=True)
    if manifest.groupby("video_id")["split"].nunique().gt(1).any():
        raise ValueError("분할 사이에 공통 영상 ID가 있습니다.")

    summary = manifest.groupby("split", sort=False).agg(
        frames=("source_file", "size"), video_ids=("video_id", "nunique"))
    distribution = manifest.groupby(["split", "behavior"], sort=False).size().rename("frames").reset_index()
    distribution["share"] = distribution["frames"] / distribution["split"].map(summary["frames"])
    out.mkdir(parents=True, exist_ok=False)
    save_csv(manifest, out, "split_manifest.csv")
    save_csv(summary.reset_index(), out, "split_summary.csv")
    save_csv(distribution, out, "class_distribution.csv")
    save_csv(failure_distribution(manifest), out, "failure_distribution.csv")
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pca_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_splits(args.pca_dir, args.output)
