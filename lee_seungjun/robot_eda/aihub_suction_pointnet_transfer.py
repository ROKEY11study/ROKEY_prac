"""Evaluate PointNet axis estimation at recorded and predicted pixels on held images."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from ultralytics import YOLO

from aihub_suction_3d_probe import read_sample
from aihub_suction_data import GraspPoseDataset
from aihub_suction_pointnet import SurfacePointNet, encode_cloud
from aihub_suction_rgbd_pilot import SuctionPilot
from aihub_suction_surface import neighbor_points
from aihub_suction_surface_robust import pca


def uv_for(idx, width, height):
    return int((idx % 16 + .5) * width / 16), int((idx // 16 + .5) * height / 16)


@torch.inference_mode()
def run(root, output):
    torch.set_num_threads(2)
    results = output / "pointnet_verified"
    rgbd = output / "rgbd_verified_replay"
    heat = SuctionPilot("early").eval()
    heat.load_state_dict(torch.load(rgbd / "rgbd_early.pt", map_location="cpu", weights_only=True)["model"])
    scale = float((rgbd / "rgbd_pilot_preprocessing.txt").read_text().partition("=")[2])
    detector = YOLO(output / "yolo_verified_segment_seed42/fit/weights/best.pt")
    models = []
    for seed in (42, 43):
        model = SurfacePointNet(False).eval()
        model.load_state_dict(torch.load(results / f"pointnet_{seed}.pt", map_location="cpu", weights_only=True))
        models.append(model)

    dataset = GraspPoseDataset(root, output / "manifest_rgbd_verified.parquet", "test")
    selected = dataset.rows.loc[dataset.rows.grasp_success.eq(1)].sample(frac=1, random_state=543)
    selected = selected.drop_duplicates("group_id").head(220).sort_values(["rgb_archive_path", "rgb_member_id"])
    training_groups = np.load(results / "train_points.npz", allow_pickle=False)["group_id"]
    if set(selected.group_id) & set(training_groups):
        raise ValueError("A test group was used for point-network training")
    detail = []
    for position in selected.index:
        item = dataset[position]
        parsed = read_sample(item)
        if parsed is None:
            continue
        image, small, _, point, intr, tf = parsed
        reference = item["label"]["grip_data"]["grip_3d_pose"]
        direction = np.asarray(tf["rotation_3x3"]).reshape(3, 3).T @ [reference[key] for key in ("roll", "pitch", "yaw")]
        direction /= np.linalg.norm(direction)
        depth = item["depth"]
        height, width = depth.shape
        d = torch.from_numpy(small.astype(np.float32))
        depth_input = torch.stack(((d / scale).clamp(0, 3), d.gt(0)))[None]
        _, logits = heat(torch.from_numpy(image).permute(2, 0, 1)[None].float()/255, depth_input)
        logits = logits.reshape(16, 16)
        known = (round(point["x"]), round(point["y"]))
        pixels = {"recorded_oracle": known, "predicted": uv_for(int(logits.argmax()), width, height)}
        prediction = detector.predict(item["rgb"][:, :, ::-1].copy(), imgsz=512, conf=.25,
                                      max_det=20, device="cpu", retina_masks=True, verbose=False)[0]
        if prediction.masks is not None:
            visible = F.adaptive_max_pool2d(prediction.masks.data.float().amax(0)[None, None], (16, 16))[0, 0]
            if visible.bool().any():
                pixels["predicted_with_mask"] = uv_for(int(logits.masked_fill(~visible.bool(), -torch.inf).argmax()),
                                                      width, height)
        for source, (u, v) in pixels.items():
            neighborhood = neighbor_points(depth, intr, u, v, 23)
            if neighborhood is None:
                continue
            points, center, _ = neighborhood
            coded = encode_cloud(points)
            if coded is None:
                continue
            coordinates, valid = coded
            plane, _ = pca(points, center)
            errors = []
            for model in models:
                prediction = model(torch.from_numpy(coordinates)[None], torch.from_numpy(valid)[None],
                                   torch.as_tensor(plane, dtype=torch.float32)[None]).numpy()[0]
                errors.append(np.degrees(np.arccos(np.clip(abs(prediction @ direction), 0, 1))))
            detail.append(dict(sample_id=item["sample_id"], group_id=item["group_id"], source=source,
                               pca_angle=np.degrees(np.arccos(np.clip(abs(plane @ direction), 0, 1))),
                               pointnet_angle=np.mean(errors), pixel_offset=np.hypot(u-known[0], v-known[1])))
    dataset.store.close()
    scores = pd.DataFrame(detail)
    scores.to_parquet(results / "test_point_transfer_errors.parquet", index=False)
    rng = np.random.default_rng(42)
    rows = []
    for source, group in scores.groupby("source"):
        delta = (group.pca_angle - group.pointnet_angle).to_numpy()
        draws = rng.integers(0, len(delta), size=(3000, len(delta)))
        lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        rows.append(dict(source=source, requested=len(selected), evaluated=len(group),
                         point_offset_median=group.pixel_offset.median(), pca_angle=group.pca_angle.mean(),
                         pointnet_angle=group.pointnet_angle.mean(), improvement=delta.mean(),
                         ci95_low=lo, ci95_high=hi))
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "test_point_transfer.csv", index=False)
    summary.to_parquet(results / "test_point_transfer.parquet", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
