"""Compare previous and current forecast errors on shared validation endpoints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aihub_state_pairs import JOINTS
from aihub_suction_manifest import group, logical


def run(results, output):
    previous = pd.read_parquet(results / "phase6/deploy/endpoint_errors.parquet")
    pairs = pd.read_parquet(results / "extension/pairs/pairs.parquet").query("role == 'val'").copy()
    pairs["group_id"] = pairs.video_id.map(logical).map(group)
    endpoints = pairs.drop_duplicates("group_id")
    previous = endpoints.merge(previous, left_on=["video_id", "frame_id_t"],
                               right_on=["video_id", "frame_id"], validate="one_to_one")
    new_errors = pd.read_parquet(output / "goal_verified_replay/offline_goal_group_errors.parquet")
    new_errors = new_errors.loc[new_errors.model.eq("rf")]
    context = new_errors.pivot(index="group_id", columns="mode", values="mse")
    comparison = previous.join(context, on="group_id", how="inner", validate="one_to_one")
    live = np.load(results / "phase6/live/predictions.npz", allow_pickle=False)
    indexes = pd.Index(live["frame_id"].astype(str)).get_indexer(comparison.frame_id_t.astype(str))
    if (indexes < 0).any():
        raise ValueError("Missing frozen phase 6 live prediction")
    if len(comparison) != len(context):
        raise ValueError("Some offline contexts lack a matching phase 6 validation endpoint")
    deltas = comparison[[f"delta_{j}" for j in JOINTS]].to_numpy()
    measured = live["delta_measured"][indexes]
    comparison["phase6_measured"] = np.square(measured - deltas).mean(1)
    comparison = comparison.rename(columns={"baseline_mse": "phase6_camera_original",
        "adapted_mse": "phase6_camera_oof", "joint": "phase7_rf_joint",
        "joint_rgb": "phase7_rf_joint_product_rgb", "joint_rgbd": "phase7_rf_joint_product_rgbd"})
    fields = ["phase6_measured", "phase6_camera_original", "phase6_camera_oof", "phase7_rf_joint",
              "phase7_rf_joint_product_rgb", "phase7_rf_joint_product_rgbd"]
    comparison[["group_id", "video_id", "frame_id_t", *fields]].to_parquet(
        output / "phase6_7_shared_endpoint_errors.parquet", index=False)
    mse = comparison[fields].to_numpy()
    draws = np.random.default_rng(42).integers(0, len(mse), size=(3000, len(mse)))
    rmse = np.sqrt(mse.mean(axis=0))
    sampled = np.sqrt(mse[draws].mean(axis=1))
    lo, hi = np.quantile(sampled, [.025, .975], axis=0)
    rows = pd.DataFrame(dict(model=fields, groups=len(mse), rmse=rmse, ci95_low=lo, ci95_high=hi))
    rows.to_csv(output / "phase6_7_shared_endpoint_comparison.csv", index=False)
    rows.to_parquet(output / "phase6_7_shared_endpoint_comparison.parquet", index=False)
    print(rows.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
