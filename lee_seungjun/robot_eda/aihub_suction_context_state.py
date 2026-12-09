"""Check whether offline product cues improve behavior and current joint estimates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aihub_suction_joint_retrieval import load_pairs
from aihub_suction_predicted_context import JOINTS, inputs


def run(results, output):
    frame, estimated = load_pairs(results, output)
    fit, conditions = inputs(results, frame)
    if set(frame.group_id[fit]) & set(frame.group_id[~fit]):
        raise ValueError("Training and validation must use distinct work groups")
    measured = frame[[f"{j}_t" for j in JOINTS]].to_numpy()
    behavior = frame.behavior_t.to_numpy()
    labels = sorted(set(behavior))
    actual = behavior[~fit]
    pose = measured[~fit]
    base = conditions["robot_rgb_estimated"]
    camera_variants = {"rgb_only": conditions["robot_rgb"], "rgb_estimated": base}
    measured_conditions = {"rgb_measured": conditions["robot_rgb_measured"]}
    for name, matrix in conditions.items():
        if name.startswith("plus_"):
            camera_variants[name] = np.c_[base, matrix[:, base.shape[1]:]]
            measured_conditions[f"measured_{name}"] = matrix
    models = camera_variants | measured_conditions
    estimates = {"frozen_visual_joints": estimated[~fit]}
    decisions, rows, per_class, per_joint = {}, [], [], []
    val = frame.loc[~fit, ["sample_id", "group_id", "frame_id_t"]].reset_index(drop=True)
    for method, feature in models.items():
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=400))
        guess = classifier.fit(feature[fit], behavior[fit]).predict(feature[~fit])
        decisions[method] = guess
        p, r, f1, support = precision_recall_fscore_support(actual, guess, labels=labels, zero_division=0)
        rows.append(dict(task="behavior", method=method, train=int(fit.sum()), val=len(val),
                         accuracy=accuracy_score(actual, guess), macro_f1=f1.mean()))
        per_class.extend(dict(method=method, label=k, precision=a, recall=b, f1=c, examples=n)
                         for k, a, b, c, n in zip(labels, p, r, f1, support))
        # Self-prediction from measured q defeats a joint-estimation comparison.
        if method in camera_variants:
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=8))
            estimates[method] = estimator.fit(feature[fit], measured[fit]).predict(feature[~fit])
    for method, predict in estimates.items():
        error = predict - pose
        rows.append(dict(task="joint", method=method, train=int(fit.sum()), val=len(val),
                         mae=np.abs(error).mean(), rmse=np.sqrt(np.square(error).mean())))
        per_joint.extend(dict(method=method, joint=j, mae=abs_e.mean(), rmse=np.sqrt(np.square(abs_e).mean()))
                         for j, abs_e in zip(JOINTS, np.abs(error).T))
    destination = output / "offline_context_state"
    destination.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(destination / "metrics.csv", index=False)
    summary.to_parquet(destination / "metrics.parquet", index=False)
    pd.DataFrame(per_class).to_csv(destination / "behavior_per_class.csv", index=False)
    pd.DataFrame(per_joint).to_csv(destination / "joint_per_axis.csv", index=False)
    pd.concat([val.assign(method=name, truth=actual, predicted=guess) for name, guess in decisions.items()],
              ignore_index=True).to_parquet(destination / "behavior_predictions.parquet", index=False)
    pd.concat([val.assign(method=name, mae=np.abs(prediction-pose).mean(1)) for name, prediction in estimates.items()],
              ignore_index=True).to_parquet(destination / "joint_errors.parquet", index=False)

    rng = np.random.default_rng(42)
    draws = rng.integers(len(val), size=(3000, len(val)))
    multiplicities = np.stack([np.bincount(draw, minlength=len(val)) for draw in draws])
    paired = []
    target_labels = np.searchsorted(labels, actual)

    def macro_f1_draws(predict):
        encoded = np.searchsorted(labels, predict)
        indices = target_labels * len(labels) + encoded
        vector = (multiplicities @ np.eye(len(labels) ** 2)[indices]).reshape(-1, len(labels), len(labels))
        correct = vector.diagonal(axis1=1, axis2=2)
        total = vector.sum(1) + vector.sum(2)
        return np.divide(2*correct, total, out=np.zeros_like(total), where=total > 0).mean(1)

    baseline_draws = macro_f1_draws(decisions["rgb_estimated"])
    base_mae = np.abs(estimates["rgb_estimated"] - pose).mean(1)
    for name in camera_variants:
        if not name.startswith("plus_"):
            continue
        lift = macro_f1_draws(decisions[name]) - baseline_draws
        error_reduction = base_mae - np.abs(estimates[name]-pose).mean(1)
        for task, values, improvement in (("behavior", lift,
                                            f1_score(actual, decisions[name], labels=labels, average="macro", zero_division=0) -
                                            f1_score(actual, decisions["rgb_estimated"], labels=labels, average="macro", zero_division=0)),
                                           ("joint", error_reduction[draws].mean(1), error_reduction.mean())):
            lo, hi = np.quantile(values, [.025, .975])
            paired.append(dict(task=task, method=name, groups=len(val), improvement=improvement, ci95_low=lo, ci95_high=hi))
    pd.DataFrame(paired).to_csv(destination / "paired_bootstrap.csv", index=False)
    cm = pd.DataFrame(confusion_matrix(actual, decisions["rgb_estimated"], labels=labels), index=labels, columns=labels)
    cm.to_csv(destination / "baseline_confusion.csv")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
