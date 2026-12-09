"""Verify frozen phase-six per-class scores and regression metrics from saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def run(results, output):
    dest = output / "robot_baseline"
    dest.mkdir(parents=True, exist_ok=True)
    classes = json.loads((results / "followup/cnn_full/action/lock.json").read_text())["classes"]
    joints = [f"j{i}" for i in range(1, 7)]
    validation = pd.read_parquet(results / "extension/full_data/frames.parquet",
                                 columns=["frame_id", "behavior", "role", *joints]).query("role == 'val'").set_index("frame_id")
    with np.load(results / "phase6/live/predictions.npz", allow_pickle=False) as data:
        ids = data["frame_id"]
        if not validation.index.is_unique or len(ids) != len(validation) or set(ids) != set(validation.index):
            raise ValueError("Saved phase-six scores must cover the complete robot validation groups")
        target = validation.loc[ids]
        truth = target.behavior.to_numpy()
        by_class = []
        summaries = []
        for mode in ("measured", "estimated", "rgb"):
            score = data[mode]
            if score.shape != (len(ids), len(classes)) or not np.isfinite(score).all():
                raise ValueError(f"Unexpected behavior predictions for {mode}")
            predicted = np.asarray(classes)[score.argmax(1)]
            precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=classes, zero_division=0)
            by_class.extend(dict(mode=mode, behavior=label, support=n, precision=p, recall=r, f1=f)
                            for label, n, p, r, f in zip(classes, support, precision, recall, f1))
            summaries.append(dict(mode=mode, frames=len(ids), macro_f1=f1.mean(), accuracy=np.mean(truth == predicted)))
            matrix = confusion_matrix(truth, predicted, labels=classes)
            pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("observed").to_csv(dest / f"confusion_{mode}.csv")
        error = data["pose"] - target[joints].to_numpy()
        joint_stats = pd.DataFrame(dict(joint=joints, frames=len(ids), mae=np.abs(error).mean(0),
                                        rmse=np.sqrt(np.square(error).mean(0))))
    endpoints = pd.read_parquet(results / "phase6/deploy/endpoint_errors.parquet")
    if endpoints.video_id.duplicated().any() or len(endpoints) != 442:
        raise ValueError("The frozen endpoint evaluation cohort changed")
    reports = {
        "behavior_classes": pd.DataFrame(by_class), "behavior_summary": pd.DataFrame(summaries),
        "visual_joint_regression": joint_stats,
        "endpoint_regression": pd.DataFrame([dict(pairs=len(endpoints), baseline_rmse=np.sqrt(endpoints.baseline_mse.mean()),
                                                   adapted_rmse=np.sqrt(endpoints.adapted_mse.mean()),
                                                   visual_joint_mae=np.abs(error).mean())]),
    }
    for key, value in reports.items():
        value.to_csv(dest / f"{key}.csv", index=False)
        value.to_parquet(dest / f"{key}.parquet", index=False)
        if key in ("behavior_summary", "endpoint_regression"):
            print(value.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
