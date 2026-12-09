"""Evaluate recorded-attempt outcome models on unseen product domains."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aihub_suction_calibration import reliability
from aihub_suction_data import ZipMembers
from aihub_suction_surface import neighborhood


def visual_features(row, store):
    def read(field):
        return store.read(row[f"{field}_archive_path"], row[f"{field}_member_id"],
                          row[f"{field}_archive_member"])

    label = json.loads(read("label"))
    intrinsics = label["camera_info"]["camera_intrinsic_param"]
    point = label["grip_data"]["grip_2d_pose"]
    u, v = round(point["x"]), round(point["y"])
    with Image.open(BytesIO(read("depth"))) as src:
        depth = np.asarray(src)
    height, width = depth.shape
    if not (0 <= u < width and 0 <= v < height):
        return None
    plane = neighborhood(depth, intrinsics, u, v, 23)
    if plane is None:
        return None
    with Image.open(BytesIO(read("rgb"))) as src:
        rgb = src.convert("RGB")
        view = np.asarray(rgb.resize((4, 4), Image.Resampling.BOX), dtype=np.float32).ravel() / 255
        crop = np.asarray(rgb.crop((max(0, u-23), max(0, v-23), min(width, u+24), min(height, v+24))),
                          dtype=np.float32) / 255
    values = np.r_[plane[1:], crop.mean(axis=(0, 1)), crop.std(axis=(0, 1)), view]
    return values if np.isfinite(values).all() else None


def run(data, output):
    start = perf_counter()
    destination = output / "domain_outcome_verified"
    destination.mkdir(exist_ok=True)
    roles = pd.read_parquet(output / "domain_protocol_verified/product_domain_holdout.parquet")
    columns = ["sample_id", "modality", "research_split", "grasp_success"]
    for field in ("depth", "rgb", "label"):
        columns += [f"{field}_{part}" for part in ("archive_path", "archive_member", "member_id")]
    manifest = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=columns)
    active = manifest.loc[manifest.modality.eq("product") & manifest.grasp_success.isin([0, 1])]
    shared = active.loc[active.research_split.eq("train"), "sample_id"].sample(2400, random_state=42)
    blocks = []
    for (_, role), chunk in roles.groupby(["axis", "role"]):
        if role == "train":
            blocks.append(chunk.loc[chunk.sample_id.isin(shared)])
        else:
            blocks.append(chunk.sample(min(300, len(chunk)), random_state=42))
    cohort = pd.concat(blocks, ignore_index=True)
    sample = active.loc[active.sample_id.isin(cohort.sample_id)].sort_values(["depth_archive_path", "depth_member_id"])
    cache_path = destination / "recorded_point_features.parquet"
    feature_columns = [f"f{index}" for index in range(58)]
    if not cache_path.exists():
        store = ZipMembers(data)
        features = []
        for _, row in sample.iterrows():
            values = visual_features(row, store)
            if values is not None:
                features.append([row.sample_id, *values])
        store.close()
        pd.DataFrame(features, columns=["sample_id", *feature_columns]).to_parquet(cache_path, index=False)
    features = pd.read_parquet(cache_path)
    cohort.to_parquet(destination / "requested_cohort.parquet", index=False)
    observations = cohort.merge(features, on="sample_id", validate="many_to_one").merge(
        active[["sample_id", "grasp_success"]], on="sample_id", validate="many_to_one")
    geometry = feature_columns[:4]
    rows, predictions = [], []
    for axis, block in observations.groupby("axis"):
        train = block.loc[block.role.eq("train")]
        y_train = train.grasp_success.astype(int)
        models = {
            "prior": (None, geometry),
            "logistic_geometry": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=350)), geometry),
            "forest_geometry": (RandomForestClassifier(n_estimators=96, min_samples_leaf=12, n_jobs=2,
                                                        random_state=42), geometry),
            "forest_geometry_rgb": (RandomForestClassifier(n_estimators=96, min_samples_leaf=12, n_jobs=2,
                                                            random_state=42), feature_columns),
        }
        for method, (model, fields) in models.items():
            if model is not None:
                model.fit(train[fields], y_train)
            for role in ("domain_validation", "domain_test"):
                held = block.loc[block.role.eq(role)]
                y = held.grasp_success.to_numpy(int)
                if set(train.group_id) & set(held.group_id):
                    raise ValueError(f"Work groups overlap for {axis} and {role}")
                probability = np.full(len(held), y_train.mean()) if model is None else model.predict_proba(held[fields])[:, 1]
                pred = probability >= .5
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                ece, _ = reliability(y, probability)
                rows.append(dict(axis=axis, role=role, domain=held.domain_value.iloc[0], method=method,
                                 train_rows=len(train), rows=len(held), success_rate=y.mean(),
                                 ap=average_precision_score(y, probability), auc=roc_auc_score(y, probability),
                                 brier=brier_score_loss(y, probability), ece=ece,
                                 balanced_accuracy=balanced_accuracy_score(y, pred),
                                 accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                                 precision=precision_score(y, pred, zero_division=0),
                                 recall=recall_score(y, pred), f1=f1_score(y, pred),
                                 tn=tn, fp=fp, fn=fn, tp=tp, threshold=.5))
                predictions.append(held[["sample_id", "group_id", "grasp_success"]].assign(
                    axis=axis, role=role, method=method, probability=probability))
    report = pd.DataFrame(rows)
    report.to_csv(destination / "domain_outcome.csv", index=False)
    report.to_parquet(destination / "domain_outcome.parquet", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(destination / "predictions.parquet", index=False)
    print(report[["axis", "role", "method", "rows", "ap", "auc", "brier"]].to_string(index=False), flush=True)
    print(f"requested_unique={len(sample)} usable_unique={len(features)} seconds={perf_counter()-start:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
