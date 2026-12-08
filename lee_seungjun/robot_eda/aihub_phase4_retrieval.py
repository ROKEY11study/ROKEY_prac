"""Audit pose retrieval against the fixed training gallery."""
import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score

from aihub_geometry_followup import group_keys, posterior_distance
from aihub_state_pairs import JOINTS


def audit(source, followup, output):
    start = monotonic()
    pose = followup / "cnn_full/pose"
    lock = json.loads((pose / "lock.json").read_text())
    frame = pd.read_parquet(source / "full_data/frames.parquet")
    if frame.groupby("video_id").role.nunique().max() != 1:
        raise ValueError("Video group leakage")
    train = frame.loc[frame.role.eq("train")]
    test = frame.loc[frame.role.eq("test")]
    scaler = joblib.load(pose / "joint_scaler.joblib")
    models = joblib.load(source / "pairs/posture_models.joblib")
    gallery = models["scaler"].transform(train[JOINTS])
    actual = test[JOINTS]
    z = models["scaler"].transform(actual)
    pca, km, gmm = (models[key] for key in ("pca", "kmeans", "gmm"))
    pc = pca.transform(z)
    probs = gmm.predict_proba(pc[:, :4])
    labels = train.behavior.to_numpy()
    truth = test.behavior.to_numpy()
    tree = cKDTree(gallery)
    _, exact = tree.query(z, k=20, workers=2)
    rf = joblib.load(source / "legacy_refits/random_forest.joblib")
    actual_f1 = f1_score(truth, rf.predict(actual), average="macro")
    detailed, summaries, j6_groups = [], [], []
    groups = group_keys(test)
    for seed in lock["seeds"]:
        key = "_".join([lock["backbone"], lock["freeze"], lock["view"], str(seed)])
        prediction = pd.DataFrame(
            scaler.inverse_transform(np.load(pose / key / "test_predictions.npy")), columns=JOINTS
        )
        if len(prediction) != len(actual):
            raise ValueError("Prediction count differs from manifest Test count")
        y = models["scaler"].transform(prediction)
        yp = pca.transform(y)
        predicted_probs = gmm.predict_proba(yp[:, :4])
        _, neighbors = tree.query(y, k=20, workers=2)
        metrics = pd.DataFrame({
            "frame_id": test.frame_id.to_numpy(), "video_id": test.video_id.to_numpy(),
            "seed": seed, "role": "historical_test",
            "native_l2": np.linalg.norm(actual.to_numpy() - prediction.to_numpy(), axis=1),
            "scaled_l2": np.linalg.norm(z - y, axis=1),
            "pca4_l2": np.linalg.norm(pc[:, :4] - yp[:, :4], axis=1),
            "km_match": km.predict(z.astype(km.cluster_centers_.dtype)) == km.predict(y.astype(km.cluster_centers_.dtype)),
            "gmm_match": probs.argmax(axis=1) == predicted_probs.argmax(axis=1),
            "posterior_l1": np.abs(probs - predicted_probs).sum(axis=1),
            "posterior_js": posterior_distance(probs, predicted_probs),
        })
        for k in (1, 5, 10, 20):
            ref, ret = exact[:, :k], neighbors[:, :k]
            matches = (ref[:, :, None] == ret[:, None, :]).any(axis=2)
            metrics[f"recall_at_{k}"] = matches.mean(axis=1)
            metrics[f"retrieved_pose_distance_at_{k}"] = np.linalg.norm(
                gallery[ret] - z[:, None, :], axis=2
            ).mean(axis=1)
            metrics[f"oracle_pose_distance_at_{k}"] = np.linalg.norm(
                gallery[ref] - z[:, None, :], axis=2
            ).mean(axis=1)
            metrics[f"retrieved_behavior_match_at_{k}"] = (labels[ret] == truth[:, None]).mean(axis=1)
            metrics[f"oracle_behavior_match_at_{k}"] = (labels[ref] == truth[:, None]).mean(axis=1)
        metrics["j6_absolute_error"] = np.abs(actual.j6.to_numpy() - prediction.j6.to_numpy())
        detailed.append(metrics)
        means = metrics.drop(columns=["frame_id", "video_id", "seed", "role"]).mean().to_dict()
        summaries.append(dict(seed=seed, role="historical_test", rows=len(metrics), **means,
                              forest_actual_macro=actual_f1,
                              forest_predicted_macro=f1_score(truth, rf.predict(prediction), average="macro"),
                              knn_actual_macro=f1_score(truth, labels[exact[:, 0]], average="macro"),
                              knn_predicted_macro=f1_score(truth, labels[neighbors[:, 0]], average="macro")))
        for axis, values in groups.items():
            errors = pd.DataFrame({"group": np.asarray(values), "error": metrics.j6_absolute_error})
            for name, rows in errors.groupby("group"):
                error = rows.error
                j6_groups.append(dict(seed=seed, axis=axis, group=name, rows=len(error),
                                      mae=error.mean(), rmse=np.sqrt(np.square(error).mean()),
                                      p95=error.quantile(.95), p99=error.quantile(.99)))
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(detailed, ignore_index=True).to_parquet(output / "retrieval_per_frame.parquet", index=False)
    for name, rows in (("retrieval", summaries), ("j6_strata", j6_groups)):
        result = pd.DataFrame(rows)
        result.to_csv(output / f"{name}.csv", index=False)
        result.to_parquet(output / f"{name}.parquet", index=False)
    print(f"Elapsed seconds: {monotonic() - start:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "followup", "output"):
        parser.add_argument(key, type=Path)
    audit(**vars(parser.parse_args()))
