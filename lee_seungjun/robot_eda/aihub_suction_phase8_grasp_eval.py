"""Lock reposition, region and axis choices on Development and score native held RGB-D."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aihub_suction_data import GraspPoseDataset
from aihub_suction_phase8_inference import Phase8Product, predict_axis
from aihub_suction_pointnet import SurfacePointNet
from aihub_suction_selected_evaluation import axis_error, inspect


def configuration(previous, output):
    p7 = json.loads((previous / "offline_selected_manifest.json").read_text())
    grasp = output / "grasp"
    names = ("baseline", "expanded", "roi")
    curves = pd.concat([pd.read_csv(grasp / f"point_{kind}_curve.csv") for kind in names], ignore_index=True)
    best_per_kind = curves.loc[curves.groupby("kind").pck_50.idxmax()]
    pick = best_per_kind.sort_values(["pck_50", "region_top5", "mean_px"], ascending=[False, False, True]).iloc[0]
    area = pd.read_csv(grasp / "region_curve.csv")
    chosen_epoch = int(area.loc[area.iou.idxmax(), "epoch"])
    return dict(product_dataset=str(previous / p7["product_dataset"]), display_segmentation=str(previous / p7["product_segmentation"]),
                point_segmentation=str(previous / p7["product_segmentation"]), point_mode=pick["kind"],
                point_epoch=int(pick.epoch), point_checkpoint=str(grasp / f"point_{pick['kind']}_best.pt"),
                region_epoch=chosen_epoch, region_checkpoint=str(grasp / "region_best.pt") if chosen_epoch else
                str(previous / p7["suction_region_model"]), robot_manifest=str(previous / p7["robot_manifest"]),
                phase7_axis=[str(previous / name) for name in p7["pointnet_axis_models"]])


def load_models(wire):
    model = SurfacePointNet(False).eval()
    checkpoint = torch.load(wire, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return [model], checkpoint["radii"]


def choose_axis(data, output, config):
    root = output / "grasp_selection"
    product = Phase8Product(config, classification=False)
    frame = pd.read_parquet(output / "rgbd_cache/val_cohort.parquet").loc[lambda d: d.grasp_success.eq(1)]
    cohort = frame.sample(n=min(200, len(frame)), random_state=408)
    ds = GraspPoseDataset(data, config["product_dataset"], "val")
    indices = ds.rows.loc[ds.rows.sample_id.isin(cohort.sample_id)].sort_values(["rgb_archive_path", "rgb_member_id"]).index
    if len(indices) != len(cohort):
        raise ValueError("The phase-eight axis development cohort is incomplete")
    variants = {mode: load_models(output / "axis" / f"{mode}_best.pt") for mode in ("radius23", "multi_radius")}
    records = []
    try:
        for idx in indices:
            sample = ds[idx]
            label = sample["label"]
            intr = label["camera_info"]["camera_intrinsic_param"]
            prediction = product.predict(sample["rgb"], sample["depth"], intr)
            xy = prediction["pixel_candidate"]
            if xy is None:
                continue
            target = label["grip_data"]["grip_3d_pose"]
            rotation = np.asarray(label["robot_tf"]["rotation_3x3"]).reshape(3, 3)
            reference = rotation.T @ [target["roll"], target["pitch"], target["yaw"]]
            axes = {"pca_23": prediction["candidate_surface_normal_camera"],
                    "phase7": prediction["learned_axis"]["axis_camera"] if prediction["learned_axis"] else None}
            with torch.inference_mode():
                for mode, (networks, radii) in variants.items():
                    axis = predict_axis(sample["depth"], intr, xy, networks, radii)
                    axes[mode] = axis["axis_camera"] if axis else None
            if all(axis is not None for axis in axes.values()):
                records.append(dict(group_id=sample["group_id"], **{name: axis_error(value, reference)
                                                                    for name, value in axes.items()}))
    finally:
        ds.store.close()
    comparison = pd.DataFrame(records)
    comparison.to_parquet(root / "axis_native_development.parquet", index=False)
    details = comparison.drop(columns="group_id")
    metrics = pd.DataFrame(dict(mean=details.mean(), median=details.median(), p95=details.quantile(.95), count=len(details)))
    metrics.to_csv(root / "axis_native_development.csv", index_label="model")
    winner = metrics.loc[["phase7", "radius23", "multi_radius"], "mean"].idxmin()
    config["axis_mode"] = winner
    if winner != "phase7":
        config["axis_checkpoint"] = str(output / "axis" / f"{winner}_best.pt")
    return config


def held(data, previous, output, config, split="holdout", label="phase8_locked"):
    root = output / "grasp_selection"
    p7 = pd.read_parquet(previous / "selected_api_held/predictions.parquet").query("role == @split")
    product = Phase8Product(config, classification=False)
    ds = GraspPoseDataset(data, config["product_dataset"], split)
    rows = ds.rows.loc[ds.rows.sample_id.isin(p7.sample_id)].sort_values(["rgb_archive_path", "rgb_member_id"])
    if len(rows) != len(p7):
        raise ValueError("The fixed phase-seven grasp comparison cohort changed")
    records = []
    try:
        for idx, metadata in zip(rows.index, rows.itertuples(index=False)):
            sample = ds[idx]
            intr = sample["label"]["camera_info"]["camera_intrinsic_param"]
            result = product.predict(sample["rgb"], sample["depth"], intr)
            row, human, prediction = inspect(sample, result)
            height, width = sample["depth"].shape
            candidate_pixels = [c["uv"] for c in result["candidates"]]
            hits = [bool(human[v*human.shape[0]//height, u*human.shape[1]//width]) for u, v in candidate_pixels]
            region = human.any()
            records.append(dict(**row, top3_region=float(any(hits[:3])) if region else np.nan,
                               top5_region=float(any(hits[:5])) if region else np.nan,
                               product_class=metadata.product_class, CR_code=metadata.CR_code, api_ms=result["elapsed_ms"]))
    finally:
        ds.store.close()
    scored = pd.DataFrame(records)
    scored.to_parquet(root / "holdout_details.parquet", index=False)
    point = []
    sources = [("phase7", p7), (label, scored)]
    for kind, frame in sources:
        for field, values in (("overall", [("all", frame)]), ("product", frame.groupby("product_class"))):
            for level, f in values:
                item = f.point_error_px.dropna()
                success = int(f.success.sum())
                axis = f.pointnet_degrees.dropna()
                point.append(dict(model=kind, grouping=field, level=level, groups=len(f), success=success,
                    point_evaluated=len(item), mean_px=item.mean(), rmse_px=np.sqrt(np.square(item).mean()),
                    **{f"pck_{t}": (item <= t).sum()/max(1, success) for t in (25,50,100)},
                    region_iou=f.intersection.sum()/max(1,f.union.sum()),
                    region_precision=f.intersection.sum()/max(1,f.proposed_pixels.sum()),
                    region_recall=f.intersection.sum()/max(1,f.human_pixels.sum()),
                    region_dice=2*f.intersection.sum()/max(1,f.proposed_pixels.sum()+f.human_pixels.sum()),
                    region_top1=f.human_region_hit.mean(), region_top3=f.top3_region.mean() if "top3_region" in f else np.nan,
                    region_top5=f.top5_region.mean() if "top5_region" in f else np.nan,
                    position_3d_rmse=np.sqrt(np.square(f.position_error.dropna()).mean()),
                    axis_mean=axis.mean(), axis_median=axis.median(), axis_p95=axis.quantile(.95), axis_evaluated=len(axis)))
    scores = pd.DataFrame(point)
    scores.to_csv(root / "holdout_summary.csv", index=False)
    scores.to_parquet(root / "holdout_summary.parquet", index=False)
    print(scores.query("grouping=='overall'").to_string(index=False), flush=True)
    cr = scored.groupby("CR_code", dropna=False).pointnet_degrees.agg(
        support="count", mean="mean", median="median", p95=lambda x: x.quantile(.95))
    cr.to_csv(root / "axis_by_CR.csv")


def run(data, previous, output):
    work = output / "grasp_selection"
    work.mkdir(exist_ok=True)
    lock = work / "selected.json"
    if lock.is_file():
        config = json.loads(lock.read_text())
    else:
        config = choose_axis(data, output, configuration(previous, output))
        lock.write_text(json.dumps(config, indent=2)+"\n")
    if not (work / "holdout_summary.parquet").is_file():
        held(data, previous, output, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "previous", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
