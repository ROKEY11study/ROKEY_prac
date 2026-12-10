"""Cache only the bounded 8th-phase RGB-D cohort and recorded local clouds."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

from aihub_suction_data import GraspPoseDataset
from aihub_suction_pointnet import encode_cloud
from aihub_suction_surface import neighbor_points
from aihub_suction_yolo import polygons


SIDE = 192


def annotation_mask(label, names, source_shape):
    out = np.zeros((SIDE, SIDE), dtype=np.uint8)
    height, width = source_shape
    for obj in label.get(names[0]) or ():
        for polygon in polygons(obj.get(names[1])):
            if len(polygon) >= 3 and np.isfinite(polygon).all():
                polygon = np.rint(polygon * [SIDE/width, SIDE/height]).astype(np.int32)
                cv2.fillPoly(out, [polygon], 1)
    return out


class CacheDataset(GraspPoseDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        label = sample["label"]
        depth = sample["depth"]
        height, width = depth.shape
        point = label["grip_data"]["grip_2d_pose"]
        uv = np.array([point["x"], point["y"]], dtype=np.float32)
        pose = label["grip_data"]["grip_3d_pose"]
        intrinsics = label["camera_info"]["camera_intrinsic_param"]
        transform = label["robot_tf"]
        rotation = np.asarray(transform["rotation_3x3"], dtype=np.float32).reshape(3, 3)
        translation = np.asarray(transform["translation_3x1"], dtype=np.float32)
        direction = rotation.T @ np.array([pose[w] for w in ("roll", "pitch", "yaw")], dtype=np.float32)
        length = np.linalg.norm(direction)
        success = label["grip_succeed"] == 1 and np.isfinite(uv).all() and np.all(uv >= 0) and np.all(uv < [width, height])
        cloud = np.zeros((2, 160, 3), dtype=np.float32)
        usable = np.zeros((2, 160), dtype=bool)
        if success and np.isfinite(length) and length > 0:
            direction /= length
            for column, radius in enumerate((15, 23)):
                support = neighbor_points(depth, intrinsics, *np.rint(uv).astype(int), radius=radius)
                coded = encode_cloud(support[0]) if support is not None else None
                if coded is not None:
                    cloud[column], usable[column] = coded
        resized_rgb = np.array(Image.fromarray(sample["rgb"]).resize((SIDE, SIDE), Image.Resampling.BILINEAR))
        resized_depth = np.array(Image.fromarray(depth).resize((SIDE, SIDE), Image.Resampling.NEAREST))
        return dict(sample_id=sample["sample_id"], rgb=resized_rgb, depth=resized_depth,
                    object_mask=annotation_mask(label, ("objects", "segmentation_points"), depth.shape),
                    region=annotation_mask(label, ("human_annotation_grasp", "annotation_points"), depth.shape),
                    uv=uv, shape=np.array([width, height]), success=success, cloud=cloud, cloud_valid=usable,
                    direction=direction, intr=np.array([intrinsics[k] for k in ("fx", "fy", "cx", "cy")]),
                    rotation=rotation, translation=translation, xyz=np.array([pose[k] for k in ("x", "y", "z")]))


def select(previous, train_n, val_n):
    frame = pd.read_parquet(previous / "manifest_rgbd_verified.parquet", filters=[("modality", "=", "product")])
    if train_n > 10000 or val_n > 1200 or min(train_n, val_n) <= 0:
        raise ValueError("Use a bounded RGB-D cohort")
    frame = frame.loc[frame.research_split.isin(["train", "val"]) & frame.grasp_success.isin([0, 1])]
    prior = previous / "selected_api_held/predictions.parquet"
    blocked = set(pd.read_parquet(prior, columns=["group_id"]).group_id)
    with np.load(previous / "mask_fusion_verified/val_inputs.npz", allow_pickle=False) as archive:
        blocked.update(archive["group"].astype(str))
    frame = frame.loc[~(frame.research_split.eq("val") & frame.group_id.isin(blocked))]
    samples = {}
    for role, limit in (("train", train_n), ("val", val_n)):
        available = frame.loc[frame.research_split.eq(role)].sample(frac=1, random_state=388).drop_duplicates("group_id")
        preferred = available.groupby("product_class").cumcount()
        samples[role] = available.assign(order=preferred).sort_values("order", kind="stable").head(limit).sort_values(
            ["rgb_archive_path", "rgb_member_id"])
    if set(samples["train"].group_id) & set(samples["val"].group_id) or len(samples["val"]) != val_n:
        raise ValueError("RGB-D groups are not uniquely assigned")
    return samples


def run(data, previous, output, train_n, val_n):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    work = output / "rgbd_cache"
    work.mkdir(parents=True, exist_ok=True)
    for role, selected in select(previous, train_n, val_n).items():
        path = work / f"{role}_cohort.parquet"
        minimal = selected[["sample_id", "group_id", "product_class", "CR_code", "grasp_success"]].reset_index(drop=True)
        if path.is_file() and not pd.read_parquet(path).equals(minimal):
            raise ValueError("Use a separate output directory for a different RGB-D cohort")
        minimal.to_parquet(path, index=False)
        batches = work / role
        batches.mkdir(exist_ok=True)
        step = 500
        for start in range(0, len(selected), step):
            destination = batches / f"{start:05}.npz"
            if destination.is_file():
                continue
            portion = selected.iloc[start:start+step]
            dataset = CacheDataset(data, portion, role)
            iterator = DataLoader(dataset, batch_size=20, num_workers=4, prefetch_factor=2)
            decoded = list(iterator)
            dataset.store.close()
            values = {name: np.concatenate([np.asarray(block[name]) for block in decoded]) for name in decoded[0]}
            if not np.array_equal(values["sample_id"], portion.sample_id.to_numpy(dtype=str)):
                raise ValueError(f"Wrong RGB-D order in {role}")
            pending = destination.with_suffix(".tmp.npz")
            np.savez_compressed(pending, **values)
            pending.replace(destination)
            print(f"{role}: {min(start+step, len(selected))}/{len(selected)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "previous", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--train-n", type=int, default=6000)
    parser.add_argument("--val-n", type=int, default=600)
    run(**vars(parser.parse_args()))
