"""Bounded PointNet-style axis regression on audited local Depth neighborhoods."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from aihub_suction_data import ZipMembers
from aihub_suction_surface import neighbor_points
from aihub_suction_surface_robust import pca


class SurfacePointNet(nn.Module):
    def __init__(self, use_pca):
        super().__init__()
        self.use_pca = use_pca
        self.encoder = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(67 if use_pca else 64, 48), nn.ReLU(), nn.Linear(48, 3))

    def forward(self, points, valid, baseline):
        encoded = self.encoder(points).masked_fill(~valid[..., None], -torch.inf).amax(dim=1)
        if self.use_pca:
            encoded = torch.cat((encoded, baseline), dim=1)
        result = self.head(encoded)
        return F.normalize(result + baseline if self.use_pca else result, dim=1)


def encode_cloud(points):
    local = points - points.mean(axis=0)
    scale = np.sqrt(np.square(local).sum(axis=1).mean())
    if not np.isfinite(scale) or scale <= 0:
        return None
    padded = np.zeros((160, 3), dtype=np.float32)
    padded[:len(local)] = local / scale
    return padded, np.arange(160) < len(local)


def load_axis_ensemble(paths):
    models = []
    for path in paths:
        model = SurfacePointNet(False).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models.append(model)
    return models


@torch.inference_mode()
def estimate_axis(depth, intrinsics, pixel, models):
    result = neighbor_points(depth, intrinsics, *pixel, radius=23)
    if result is None:
        return None
    points, _, _ = result
    encoded = encode_cloud(points)
    if encoded is None:
        return None
    coordinates, valid = [torch.from_numpy(item)[None] for item in encoded]
    vectors = np.array([model(coordinates, valid, None).numpy()[0] for model in models])
    # Average projectors so two equal axes with opposite signs reinforce.
    eigenvalues, basis = np.linalg.eigh(vectors.T @ vectors / len(vectors))
    axis = basis[:, -1]
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    return dict(axis_camera=axis.tolist(), sign_convention="largest_absolute_component_positive",
                sign_is_arbitrary=True, ensemble_agreement=float(eigenvalues[-1]), neighborhood_radius_pixels=23)


def build_features(root, output, destination):
    fields = ["sample_id", "group_id", "research_split", "modality", "grasp_success"]
    for source in ("label", "depth"):
        fields.extend(f"{source}_{field}" for field in ("archive_path", "archive_member", "member_id"))
    manifest = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=fields)
    product = manifest.loc[manifest.modality.eq("product") & manifest.grasp_success.eq(1)]
    cohorts = []
    store = ZipMembers(root)

    def member(row, key):
        return store.read(getattr(row, f"{key}_archive_path"), getattr(row, f"{key}_member_id"),
                          getattr(row, f"{key}_archive_member"))

    for role, size in (("train", 1600), ("val", 450)):
        selected = product.loc[product.research_split.eq(role)].sample(
            frac=1, random_state=617).drop_duplicates("group_id").head(size)
        selected = selected.sort_values(["depth_archive_path", "depth_member_id"])
        rows = []
        for row in selected.itertuples(index=False):
            data = json.loads(member(row, "label"))
            point = data["grip_data"]["grip_2d_pose"]
            pose = data["grip_data"]["grip_3d_pose"]
            with Image.open(BytesIO(member(row, "depth"))) as image:
                depth = np.asarray(image)
            entries = neighbor_points(depth, data["camera_info"]["camera_intrinsic_param"],
                                      round(point["x"]), round(point["y"]), 23)
            if entries is None:
                continue
            points, center, _ = entries
            rotation = np.asarray(data["robot_tf"]["rotation_3x3"]).reshape(3, 3)
            reference = rotation.T @ np.array([pose[k] for k in ("roll", "pitch", "yaw")])
            reference /= np.linalg.norm(reference)
            axis, _ = pca(points, center)
            coded = encode_cloud(points)
            if coded is None:
                continue
            rows.append((row.sample_id, row.group_id, *coded, axis, reference))
        ids, groups, points, valid, baseline, reference = zip(*rows)
        np.savez(destination / f"{role}_points.npz", sample_id=ids, group_id=groups,
                 points=np.stack(points), valid=np.stack(valid), baseline=np.stack(baseline).astype(np.float32),
                 reference=np.stack(reference).astype(np.float32))
        cohorts.append(set(groups))
    store.close()
    if cohorts[0] & cohorts[1]:
        raise ValueError("The point-cloud evaluation overlaps training work groups")


def run(root, output):
    torch.set_num_threads(2)
    start = perf_counter()
    destination = output / "pointnet_verified"
    destination.mkdir(exist_ok=True)
    if not all((destination / f"{role}_points.npz").exists() for role in ("train", "val")):
        build_features(root, output, destination)
    train, val = [dict(np.load(destination / f"{role}_points.npz", allow_pickle=False)) for role in ("train", "val")]
    if set(train["group_id"]) & set(val["group_id"]):
        raise ValueError("Training and evaluation point clouds share groups")
    keys = ("points", "valid", "baseline", "reference")
    tx, mask, baseline, target = (torch.from_numpy(train[key]) for key in keys)
    vx, vm, vb, vt = (torch.from_numpy(val[key]) for key in keys)
    output_rows = []
    candidates = [("pca", vb)]
    for seed in (42, 43):
        for use_pca in (False, True):
            torch.manual_seed(seed)
            name = f"{'pca_residual' if use_pca else 'pointnet'}_{seed}"
            model = SurfacePointNet(use_pca)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            errors = []
            for epoch in range(16):
                losses = []
                for index in torch.randperm(len(tx)).split(64):
                    optimizer.zero_grad(set_to_none=True)
                    pred = model(tx[index], mask[index], baseline[index])
                    loss = (1 - (pred * target[index]).sum(dim=1).abs()).mean()
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                errors.append(dict(epoch=epoch+1, train_loss=np.mean(losses), method=name))
            pd.DataFrame(errors).to_csv(destination / f"{name}_history.csv", index=False)
            torch.save(model.state_dict(), destination / f"{name}.pt")
            with torch.inference_mode():
                candidates.append((name, model(vx, vm, vb)))
    for name, pred in candidates:
        error = torch.rad2deg(torch.acos((pred * vt).sum(dim=1).abs().clamp(0, 1))).numpy()
        output_rows.append(pd.DataFrame(dict(method=name, axis_angle_deg=error,
                                             group_id=val["group_id"], sample_id=val["sample_id"])))
    details = pd.concat(output_rows, ignore_index=True)
    details.to_parquet(destination / "axis_errors.parquet", index=False)
    summary = details.groupby("method").axis_angle_deg.agg(groups="size", mean_angle="mean", median_angle="median")
    summary.to_csv(destination / "axis_comparison.csv")
    print(summary.to_string(), f"train_groups={len(tx)} seconds={perf_counter()-start:.1f}", sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
