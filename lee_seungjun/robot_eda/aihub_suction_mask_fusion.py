"""Compare RGB-D fusion and segmentation-mask inputs on shared work groups."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO

from aihub_suction_data import GraspPoseDataset
from aihub_suction_rgbd_pilot import SuctionPilot, encoder
from aihub_suction_yolo import polygons


class LateHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = SuctionPilot("rgb")
        self.depth = SuctionPilot("depth")

    def forward(self, image, depth, _mask):
        return tuple((a + b) / 2 for a, b in zip(self.rgb(image, depth), self.depth(image, depth)))


class EarlyHead(nn.Module):
    def __init__(self, use_mask):
        super().__init__()
        self.use_mask = use_mask
        self.visual = encoder(6 if use_mask else 5)
        self.heatmap = nn.Conv2d(96, 1, 1)
        self.outcome = nn.Linear(96, 1)

    def forward(self, image, depth, mask):
        features = self.visual(torch.cat((image, depth, mask) if self.use_mask else (image, depth), dim=1))
        return self.outcome(features.mean((2, 3))).squeeze(1), self.heatmap(features).flatten(1)


def load_mask_checkpoint(path):
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        saved = torch.load(path, weights_only=True, map_location="cpu")
    return saved


def rasterize(components, width, height):
    mask = np.zeros((128, 128), dtype=np.uint8)
    for component in components:
        points = np.asarray(component).reshape(-1, 2)
        if len(points) >= 3 and np.isfinite(points).all():
            pixel = np.rint(points * [128 / width, 128 / height]).astype(np.int32)
            cv2.fillPoly(mask, [pixel], 1)
    return mask


def prepare(root, output, destination, budgets):
    source = output / "manifest_rgbd_verified.parquet"
    verified_detector = output / "yolo_verified_segment_seed42"
    detector_groups = set(pd.read_parquet(verified_detector / "staged_instances.parquet",
                                          columns=["group_id"]).group_id)
    frame = pd.read_parquet(source)
    frame = frame.loc[frame.modality.eq("product") & frame.grasp_success.isin([0, 1]) &
                      ~frame.group_id.isin(detector_groups)]
    detector = YOLO(verified_detector / "fit/weights/best.pt")
    for role, count in budgets:
        cache = destination / f"{role}_inputs.npz"
        if cache.is_file():
            continue
        chosen = frame.loc[frame.research_split.eq(role)].sample(frac=1, random_state=73)
        chosen = chosen.drop_duplicates("group_id").head(count).sort_values(["rgb_archive_path", "rgb_member_id"])
        ds = GraspPoseDataset(root, chosen, role)
        samples = []
        for start in range(0, len(ds), 8):
            batch = [ds[index] for index in range(start, min(start+8, len(ds)))]
            bgr = [item["rgb"][:, :, ::-1].copy() for item in batch]
            results = detector.predict(bgr, imgsz=512, conf=.25, max_det=20, device=0, verbose=False)
            for item, result in zip(batch, results):
                label = item["label"]
                h, w = item["depth"].shape
                rgb = np.asarray(Image.fromarray(item["rgb"]).resize((128, 128), Image.Resampling.BILINEAR))
                depth = np.asarray(Image.fromarray(item["depth"]).resize((128, 128), Image.Resampling.NEAREST))
                oracle = rasterize((poly for obj in label.get("objects", [])
                                    for poly in polygons(obj.get("segmentation_points"))), w, h)
                predicted = rasterize(result.masks.xy if result.masks is not None else (), w, h)
                point = label["grip_data"]["grip_2d_pose"]
                samples.append((item["sample_id"], item["group_id"], rgb, depth, predicted, oracle,
                                [point["x"]/w, point["y"]/h], [w, h], int(label["grip_succeed"])))
        ds.store.close()
        names = ("sample_id","group","rgb","depth","predicted","oracle","uv","dimensions","success")
        np.savez(cache.with_suffix(".tmp.npz"), **dict(zip(names, map(np.stack, zip(*samples)))))
        cache.with_suffix(".tmp.npz").replace(cache)


def run(root, output, epochs, test_only=False):
    started = perf_counter()
    destination = output / "mask_fusion_verified"
    destination.mkdir(exist_ok=True)
    held_role = "test" if test_only else "val"
    budgets = (("test", 300),) if test_only else (("train", 850), ("val", 240))
    prepare(root, output, destination, budgets)
    train, val = [dict(np.load(destination / f"{role}_inputs.npz", allow_pickle=False))
                  for role in ("train", held_role)]
    if set(train["group"]) & set(val["group"]):
        raise ValueError("Work groups overlap")
    scale = np.quantile(train["depth"][train["depth"] > 0], .95)

    def tensors(data, mode):
        def tensor(name):
            return torch.as_tensor(data[name], device="cuda").float()
        depth = tensor("depth")
        shape = torch.stack(((depth / scale).clamp(0, 3), depth.gt(0)), dim=1)
        mask_name = "oracle" if mode == "early_oracle" else "predicted"
        return tensor("rgb").permute(0, 3, 1, 2) / 255, shape, tensor(mask_name)[:, None], tensor("success"), tensor("uv")

    coordinates = (torch.arange(16, device="cuda") + .5) / 16
    grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    pixels = torch.stack((grid_x, grid_y), -1).reshape(-1, 2)
    rows, details = [], []
    for seed in (42, 43):
        for mode in ("early", "late", "early_predicted_mask", "early_oracle"):
            torch.manual_seed(seed)
            model = (LateHead() if mode == "late" else EarlyHead(mode.startswith("early_"))).cuda()
            tr, va = tensors(train, mode), tensors(val, mode)
            checkpoint = destination / f"{mode}_{seed}.pt"
            if test_only:
                saved = load_mask_checkpoint(checkpoint)
                if saved["depth_scale"] != float(scale):
                    raise ValueError("Training Depth scale differs from the checkpoint")
                model.load_state_dict(saved["model"])
            else:
                optimization = torch.optim.AdamW(model.parameters(), lr=.001)
                amp = torch.amp.GradScaler("cuda")
                for _ in range(epochs):
                    model.train()
                    for ids in torch.randperm(len(tr[0]), device="cuda").split(64):
                        rgb, depth, mask, y, target = (tensor[ids] for tensor in tr)
                        valid = y.bool() & torch.isfinite(target).all(1) & ((target >= 0) & (target <= 1)).all(1)
                        optimization.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", torch.float16):
                            classification, heatmap = model(rgb, depth, mask)
                            loss = F.binary_cross_entropy_with_logits(classification, y)
                            if valid.any():
                                density = (-((pixels[None] - target[valid, None])**2).sum(2)/(2*.055**2)).softmax(1)
                                loss = loss - (density * heatmap[valid].float().log_softmax(1)).sum(1).mean()
                        amp.scale(loss).backward()
                        amp.step(optimization)
                        amp.update()
            model.eval()
            with torch.inference_mode():
                predictions = [model(*(tensor[ids] for tensor in va[:3]))
                               for ids in torch.arange(len(va[0]), device="cuda").split(64)]
                probs = torch.cat([pred[0] for pred in predictions]).sigmoid().cpu().numpy()
                candidate = pixels[torch.cat([pred[1] for pred in predictions]).argmax(1)].cpu().numpy()
            y = val["success"]
            valid = (y == 1) & np.isfinite(val["uv"]).all(1) & ((val["uv"] >= 0) & (val["uv"] <= 1)).all(1)
            error = np.linalg.norm((candidate - val["uv"]) * val["dimensions"], axis=1)
            rows.append(dict(mode=mode, seed=seed, train=len(train["group"]), val=len(val["group"]),
                             point_groups=int(valid.sum()), point_mae_pixels=error[valid].mean(),
                             point_pck50=(error[valid] <= 50).mean(), ap=average_precision_score(y, probs),
                             auc=roc_auc_score(y, probs), balanced_accuracy=balanced_accuracy_score(y, probs>=.5),
                             brier=brier_score_loss(y, probs),
                             predicted_mask_coverage=val["predicted"].any(axis=(1, 2)).mean()))
            details.append(pd.DataFrame(dict(mode=mode, seed=seed, group_id=val["group"],
                                             point_pixels=np.where(valid, error, np.nan), success=y, probability=probs)))
            if not test_only:
                torch.save(dict(model=model.state_dict(), depth_scale=float(scale)), checkpoint)
    summary = pd.DataFrame(rows)
    name = "held_comparison" if test_only else "mask_fusion_comparison"
    summary.to_csv(destination / f"{name}.csv", index=False)
    summary.to_parquet(destination / f"{name}.parquet", index=False)
    detail_name = "held_prediction_details" if test_only else "prediction_details"
    pd.concat(details, ignore_index=True).to_parquet(destination / f"{detail_name}.parquet", index=False)
    print(summary.to_string(index=False), f"seconds={perf_counter()-started:.1f}", sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--test-only", action="store_true")
    run(**vars(parser.parse_args()))
