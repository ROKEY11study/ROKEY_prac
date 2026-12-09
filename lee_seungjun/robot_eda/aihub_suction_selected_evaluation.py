"""Evaluate the fixed offline API on independent product Test and Holdout groups."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from aihub_suction_data import GraspPoseDataset
from aihub_suction_mask_fusion import rasterize
from aihub_suction_offline_inference import OfflineObservations
from aihub_suction_surface import neighborhood
from aihub_suction_yolo import polygons


def axis_error(axis, reference):
    cosine = abs(np.asarray(axis) @ reference / np.linalg.norm(reference))
    return np.degrees(np.arccos(np.clip(cosine, 0, 1)))


def inspect(sample, result):
    label = sample["label"]
    depth = sample["depth"]
    h, w = depth.shape
    target = label["grip_data"]["grip_2d_pose"]
    true_uv = np.array([target["x"], target["y"]])
    success = label["grip_succeed"] == 1
    pixel = result["pixel_candidate"]
    human = rasterize((part for region in label.get("human_annotation_grasp") or ()
                       for part in polygons(region.get("annotation_points"))), w, h).astype(bool)
    shape = result["suction_region"]["shape"]
    predicted = np.zeros(np.prod(shape), dtype=bool)
    for start, length in result["suction_region"]["positive_runs"]:
        predicted[start:start + length] = True
    predicted = predicted.reshape(shape)
    row = dict(sample_id=sample["sample_id"], group_id=sample["group_id"], success=success,
               proposal_available=pixel is not None, human_pixels=int(human.sum()),
               proposed_pixels=int(predicted.sum()), intersection=int((human & predicted).sum()),
               union=int((human | predicted).sum()), true_u=true_uv[0], true_v=true_uv[1])
    if pixel is None:
        return row, human, predicted

    u, v = pixel
    row.update(predicted_u=u, predicted_v=v)
    if success and np.isfinite(true_uv).all() and ((true_uv >= 0) & (true_uv < [w, h])).all():
        row["point_error_px"] = np.linalg.norm(pixel - true_uv)
        if human.any():
            row["human_region_hit"] = float(human[v * shape[0] // h, u * shape[1] // w])
    if not success:
        return row, human, predicted

    pose = label["grip_data"]["grip_3d_pose"]
    transform = label["robot_tf"]
    rotation = np.asarray(transform["rotation_3x3"]).reshape(3, 3)
    translation = np.asarray(transform["translation_3x1"])
    reference = rotation.T @ [pose[key] for key in ("roll", "pitch", "yaw")]
    xyz = result["candidate_position_camera_depth_code"]
    if xyz is not None:
        annotated = np.array([pose[k] for k in ("x", "y", "z")])
        error = rotation @ (np.asarray(xyz) / 1000) + translation - annotated
        row.update(position_error=np.linalg.norm(error), absolute_x=abs(error[0]),
                   absolute_y=abs(error[1]), absolute_z=abs(error[2]))
    if np.isfinite(reference).all() and np.linalg.norm(reference) > 0:
        normal = result["candidate_surface_normal_camera"]
        if normal is not None:
            row["pca_api_degrees"] = axis_error(normal, reference)
        matched = neighborhood(depth, label["camera_info"]["camera_intrinsic_param"], u, v, 23)
        if matched is not None:
            row["pca_matched_degrees"] = axis_error(matched[0], reference)
        axis = result["learned_axis"]
        if axis is not None:
            row["pointnet_degrees"] = axis_error(axis["axis_camera"], reference)
    return row, human, predicted


def example_plot(sample, row, human, predicted, result, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    h, w = sample["depth"].shape
    extent = (0, w, h, 0)
    for ax, mask, title in zip(axes, (human, predicted), ("Annotated region", "RGB-D region prediction")):
        ax.imshow(sample["rgb"])
        ax.imshow(np.ma.masked_where(~mask, mask), extent=extent, cmap="spring", vmin=0, vmax=1, alpha=.5)
        for polygon in result["instance_polygons"]:
            poly = np.array([*polygon, polygon[0]])
            ax.plot(poly[:, 0], poly[:, 1], color="cyan", linewidth=.8)
        ax.scatter(row["true_u"], row["true_v"], color="white", edgecolors="black", label="Recorded point")
        ax.scatter(row["predicted_u"], row["predicted_v"], marker="x", color="red", label="Predicted point")
        ax.set_title(title)
        ax.axis("off")
        ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def summary(frame):
    rows = []
    rng = np.random.default_rng(42)
    for role, section in frame.groupby("role", sort=False):
        valid = section.point_error_px.dropna()
        paired = section.dropna(subset=["pca_api_degrees", "pointnet_degrees"])
        matched = section.dropna(subset=["pca_matched_degrees", "pointnet_degrees"])
        row = dict(role=role, groups=len(section), successes=int(section.success.sum()),
                   proposals=int(section.proposal_available.sum()), point_evaluated=len(valid),
                   point_mae_px=valid.mean(), point_rmse_px=np.sqrt(np.square(valid).mean()),
                   pck50_complete=(valid <= 50).mean(),
                   pck50_all_success=(valid <= 50).sum() / section.success.sum(),
                   human_region_evaluated=int(section.human_region_hit.count()),
                   human_region_hit=section.human_region_hit.mean(),
                   region_iou=section.intersection.sum() / section.union.sum(),
                   region_precision=section.intersection.sum() / section.proposed_pixels.sum(),
                   region_recall=section.intersection.sum() / section.human_pixels.sum(),
                   position_evaluated=int(section.position_error.count()),
                   position_mean_distance=section.position_error.mean(),
                   position_rmse=np.sqrt(np.square(section.position_error).mean()),
                   **section[["absolute_x", "absolute_y", "absolute_z"]].mean().to_dict())
        for name, values, baseline in (("api", paired, "pca_api_degrees"), ("matched", matched, "pca_matched_degrees")):
            delta = values[baseline].to_numpy() - values.pointnet_degrees.to_numpy()
            draws = rng.integers(len(delta), size=(3000, len(delta)))
            lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            row.update({f"{name}_axis_pairs": len(values), f"{name}_pca_mean_degrees": values[baseline].mean(),
                        f"{name}_pointnet_mean_degrees": values.pointnet_degrees.mean(),
                        f"{name}_axis_improvement": delta.mean(),
                        f"{name}_axis_ci95_low": lo, f"{name}_axis_ci95_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def run(data, output):
    torch.set_num_threads(2)
    model = OfflineObservations(output / "offline_selected_manifest.json")
    manifest = pd.read_parquet(output / model.config["product_dataset"])
    with np.load(output / "mask_fusion_verified/test_inputs.npz", allow_pickle=False) as bundle:
        test_ids = bundle["sample_id"]
    results = []
    cohorts_path = output / "selected_api_held"
    cohorts_path.mkdir(exist_ok=True)
    for role in ("test", "holdout"):
        dataset = GraspPoseDataset(data, manifest, role)
        if role == "test":
            selected = dataset.rows.loc[dataset.rows.sample_id.isin(test_ids)]
            if len(selected) != len(test_ids) or set(selected.sample_id) != set(test_ids):
                raise ValueError("The fixed Test cohort does not match its manifest")
        else:
            selected = dataset.rows.loc[dataset.rows.grasp_success.isin([0, 1])].sample(frac=1, random_state=73)
            selected = selected.drop_duplicates("group_id").head(len(test_ids))
        ordered = selected.sort_values(["rgb_archive_path", "rgb_member_id"])
        if ordered.group_id.duplicated().any():
            raise ValueError("Expected one sample per work group")
        example_drawn = False
        try:
            for i, meta in zip(ordered.index, ordered.itertuples()):
                sample = dataset[i]
                result = model.predict(sample["rgb"], sample["depth"],
                                       sample["label"]["camera_info"]["camera_intrinsic_param"],
                                       sample_id=sample["sample_id"])["product_observation"]
                row, human, prediction = inspect(sample, result)
                results.append(dict(role=role, product_class=meta.product_class, **row))
                if not example_drawn and row.get("point_error_px") is not None and human.any():
                    example_plot(sample, row, human, prediction, result, cohorts_path / f"{role}_points.png")
                    (cohorts_path / f"{role}_example.json").write_text(json.dumps(result, allow_nan=False))
                    example_drawn = True
        finally:
            dataset.store.close()
    details = pd.DataFrame(results)
    details.to_parquet(cohorts_path / "predictions.parquet", index=False)
    metrics = summary(details)
    metrics.to_csv(cohorts_path / "metrics.csv", index=False)
    metrics.to_parquet(cohorts_path / "metrics.parquet", index=False)
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
