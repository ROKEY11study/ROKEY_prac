"""Fit the bounded RGB-D heatmap and affordance candidates on fresh development groups."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO

from aihub_suction_affordance import UNetLite
from aihub_suction_mask_fusion import EarlyHead, load_mask_checkpoint
from aihub_suction_rgbd_pilot import encoder
from aihub_suction_yolo_scale import stage_archive


class ROIHeatmap(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = encoder(6)
        self.head = nn.Sequential(nn.ConvTranspose2d(96, 32, 2, 2), nn.SiLU(), nn.Conv2d(32, 1, 1))

    def forward(self, inputs):
        return self.head(self.backbone(inputs))[:, 0]


def load_shards(root, role):
    parts = [dict(np.load(path, allow_pickle=False)) for path in sorted((root / role).glob("*.npz"))]
    frame = pd.read_parquet(root / f"{role}_cohort.parquet")
    content = {key: np.concatenate([p[key] for p in parts]) for key in ("sample_id", "rgb", "depth", "object_mask",
                                                                       "region", "uv", "shape", "success")}
    if not np.array_equal(content["sample_id"], frame.sample_id.to_numpy(dtype=str)):
        raise ValueError(f"Incomplete or mismatched RGB-D cache: {role}")
    return content


def development_masks(data, previous, output, content):
    path = output / "val_predicted_masks.npy"
    if path.is_file():
        masks = np.load(path, allow_pickle=False)
        if len(masks) != len(content["sample_id"]):
            raise ValueError("Unexpected prediction cache length")
        return masks
    fields = ["sample_id", "objects", "width", "height", "rgb_archive_path", "rgb_archive_member", "rgb_member_id"]
    manifest = pd.read_parquet(previous / "manifest_rgbd_verified.parquet", columns=fields,
                               filters=[("modality", "=", "product"), ("research_split", "=", "val")])
    selected = pd.DataFrame(dict(sample_id=content["sample_id"], position=np.arange(len(content["sample_id"]))))
    selected = selected.merge(manifest, on="sample_id", validate="one_to_one")
    staged = output / "staged_development"
    for suffix in ("images", "labels"):
        (staged / suffix).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(stage_archive, data, staged, name, rows)
                for name, rows in selected.groupby("rgb_archive_path", sort=False)]
        ready = {i for job in jobs for i in job.result()}
    source = json.loads((previous / "offline_selected_manifest.json").read_text())["product_segmentation"]
    detector = YOLO(previous / source)
    size = content["object_mask"].shape[-1]
    output_masks = np.zeros((len(content["sample_id"]), size, size), dtype=bool)
    paths = [staged / "images" / f"{position:06}.jpg" for position in sorted(ready)]
    for start in range(0, len(paths), 8):
        for result in detector.predict(paths[start:start+8], imgsz=512, conf=.25, max_det=50,
                                       device=0, retina_masks=True, verbose=False):
            if result.masks is not None:
                full = result.masks.data.amax(0, keepdim=True)[None].float()
                mask = F.interpolate(full, size=(size, size), mode="nearest")[0, 0]
                output_masks[int(Path(result.path).stem)] = mask.cpu().numpy() > 0
    np.save(path, output_masks)
    return output_masks


def warp(mask, padding=.10):
    trans = np.zeros((len(mask), 6), dtype=np.float32)
    for i, image in enumerate(mask):
        ys, xs = np.nonzero(image)
        h, w = image.shape
        if not len(xs):
            trans[i] = [1, 0, 0, 0, 1, 0]
            continue
        x1, x2 = xs.min()/w, (xs.max()+1)/w
        y1, y2 = ys.min()/h, (ys.max()+1)/h
        dx, dy = max(x2-x1, .05)*padding, max(y2-y1, .05)*padding
        x1, x2, y1, y2 = max(0, x1-dx), min(1, x2+dx), max(0, y1-dy), min(1, y2+dy)
        trans[i] = [max(x2-x1, .01), 0, x1+x2-1, 0, max(y2-y1, .01), y1+y2-1]
    return torch.as_tensor(trans.reshape(-1, 2, 3))


def batch(inputs, mask, indices, depth_scale, size, transform=None):
    rgb = torch.as_tensor(inputs["rgb"][indices], device="cuda").permute(0, 3, 1, 2).float()/255
    depth = torch.as_tensor(inputs["depth"][indices], device="cuda").float()
    z = torch.stack(((depth/depth_scale).clamp(0, 3), depth.gt(0).float()), dim=1)
    region = torch.as_tensor(mask[indices], device="cuda").float()[:, None]
    if transform is None:
        return (F.interpolate(rgb, size=(size, size), mode="bilinear", align_corners=False),
                F.interpolate(z, size=(size, size), mode="nearest"),
                F.interpolate(region, size=(size, size), mode="nearest"))
    matrix = transform[indices].cuda()
    grid = F.affine_grid(matrix, (len(indices), 6, size, size), align_corners=False)
    return (F.grid_sample(rgb, grid, align_corners=False),
            F.grid_sample(z, grid, mode="nearest", align_corners=False),
            F.grid_sample(region, grid, mode="nearest", align_corners=False))


def uv_targets(content, indices, transform):
    uv = torch.as_tensor(content["uv"][indices] / content["shape"][indices], dtype=torch.float32, device="cuda")
    if transform is not None:
        matrix = transform[indices].cuda()
        scale = torch.stack((matrix[:, 0, 0], matrix[:, 1, 1]), dim=1)
        uv = ((2*uv-1-matrix[:, :, 2]) / scale + 1) / 2
    return uv


def points(logits, mask, k, transform=None, *, threshold=0., separation=1):
    side = logits.shape[-1]
    visible = F.adaptive_max_pool2d(mask, (side, side))[:, 0] > 0
    values = logits.float().masked_fill(~visible, -torch.inf).clone()
    if threshold:
        peak = logits.detach().float().masked_fill(~visible, -torch.inf).flatten(1).softmax(1).reshape_as(values)
        relative = peak / peak.amax(dim=(1,2), keepdim=True).clamp_min(1e-12)
        values.masked_fill_(relative < threshold, -torch.inf)
    sequence = []
    index = torch.arange(side, device=values.device)
    for _ in range(k):
        scores, j = values.flatten(1).max(1)
        x, y = j % side, j // side
        uv = torch.stack((x, y), dim=1).float().add(.5) / side
        if transform is not None:
            uv = (torch.bmm(transform[:, :, :2], (2*uv-1)[:, :, None]).squeeze(-1)+transform[:, :, 2]+1)/2
        uv = uv.masked_fill(~scores.isfinite()[:, None], torch.nan)
        sequence.append(uv)
        blocked = ((index[None, :, None]-y[:, None, None]).abs() <= separation) & (
            (index[None, None, :]-x[:, None, None]).abs() <= separation)
        values.masked_fill_(blocked, -torch.inf)
    return torch.stack(sequence, dim=1).cpu().numpy()


def point_metrics(content, uv):
    coords = uv*content["shape"][:, None, :]
    error = np.linalg.norm(coords - content["uv"][:, None, :], axis=2)
    valid = content["success"]
    # An unavailable candidate counts as a miss in PCK and region coverage.
    pck = {f"pck_{cut}": np.mean(error[valid, 0] <= cut) for cut in (25, 50, 100)}
    h, w = content["region"].shape[-2:]
    ix = np.nan_to_num(uv[..., 0]*w, nan=0.).astype(int).clip(0, w-1)
    iy = np.nan_to_num(uv[..., 1]*h, nan=0.).astype(int).clip(0, h-1)
    hits = content["region"][np.arange(len(ix))[:, None], iy, ix].astype(bool) & np.isfinite(uv).all(axis=-1)
    measured = error[valid, 0]
    have_region = content["region"].any(axis=(1, 2))
    return dict(mean_px=np.nanmean(measured), rmse_px=np.sqrt(np.nanmean(measured**2)), coverage=np.isfinite(measured).mean(),
                successful=int(valid.sum()), region_top1=hits[have_region, 0].mean(),
                region_top3=hits[have_region, :3].any(1).mean(), region_top5=hits[have_region, :5].any(1).mean(), **pck)


def point_output(net, x, kind):
    rgb, depth, mask = x
    if kind == "roi":
        return net(torch.cat(x, dim=1))
    return net(rgb, depth, mask)[1].reshape(-1, 16, 16)


def fit_point(previous, output, train, val, predicted, kind, epochs):
    source = load_mask_checkpoint(previous / "mask_fusion_verified/early_predicted_mask_43.pt")
    size = 192 if kind == "roi" else 128
    net = (ROIHeatmap() if kind == "roi" else EarlyHead(True)).cuda()
    scale = float(source["depth_scale"])
    if kind != "roi":
        net.load_state_dict(source["model"])
    train_mask = train["object_mask"].copy()
    train_transform = warp(train_mask) if kind == "roi" else None
    val_transform = warp(predicted) if kind == "roi" else None
    rng = np.random.default_rng(42)
    active = np.flatnonzero(train["success"])
    history = []
    best, stall = -1., 0
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0005)
    scaler = torch.amp.GradScaler("cuda")
    first = 1
    stored = output / f"point_{kind}_latest.pt"
    if kind != "baseline" and stored.is_file():
        saved = torch.load(stored, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        first, history, best, stall = saved["epoch"]+1, saved["history"], saved["best"], saved["stall"]
    for epoch in range(first, epochs+1):
        start = perf_counter()
        if kind != "baseline" and stall < 3:
            net.train()
            for subset in np.array_split(rng.permutation(active), max(1, len(active)//32)):
                x = batch(train, train_mask, subset, scale, size, train_transform)
                rgb, z, mask = x
                # Training masks come from annotation and receive small coverage noise.
                margin = rng.choice((-1, 0, 1))
                if margin:
                    smooth = F.max_pool2d(mask if margin > 0 else 1-mask, 3, stride=1, padding=1)
                    mask = smooth if margin > 0 else 1-smooth
                target = uv_targets(train, subset, train_transform)
                good = (target >= 0).all(1) & (target < 1).all(1)
                if not good.any():
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = point_output(net, (rgb,z,mask), kind)
                    side = logits.shape[-1]
                    xy = (target[good] * side).long().clamp(0, side-1)
                    loss = F.cross_entropy(logits[good].flatten(1), xy[:, 1]*side + xy[:, 0])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        net.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            candidates = []
            for subset in np.array_split(np.arange(len(predicted)), max(1, len(predicted)//32)):
                x = batch(val, predicted, subset, scale, size, val_transform)
                matrix = val_transform[subset].cuda() if val_transform is not None else None
                heatmap = point_output(net, x, kind)
                candidates.append(points(heatmap, x[2], 5, matrix))
        prediction = np.concatenate(candidates)
        scores = {name: value.item() if isinstance(value, np.generic) else value
                  for name, value in point_metrics(val, prediction).items()}
        row = dict(kind=kind, epoch=epoch, seconds=perf_counter()-start, **scores)
        history.append(row)
        print(row, flush=True)
        if row["pck_50"] > best:
            best, stall = row["pck_50"], 0
            torch.save(dict(model=net.state_dict(), depth_scale=scale, kind=kind, size=size), output / f"point_{kind}_best.pt")
            np.savez(output / f"point_{kind}_development.npz", sample_id=val["sample_id"], uv=prediction)
        else:
            stall += 1
        pd.DataFrame(history).to_csv(output / f"point_{kind}_curve.csv", index=False)
        if kind != "baseline":
            pending = stored.with_suffix(".tmp")
            torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                            best=best, stall=stall, history=history, epoch=epoch), pending)
            pending.replace(stored)
        if stall >= 3:
            break


def region_fit(previous, output, train, val, predicted, epochs):
    saved = torch.load(previous / "affordance_verified/affordance_rgbd.pt", map_location="cpu", weights_only=True)
    scale = float(saved["depth_raw_p95"])
    net = UNetLite(5).cuda()
    net.load_state_dict(saved["model"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0005)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(42)
    metrics, best, patience = [], -1., 0
    for epoch in range(epochs+1):
        start = perf_counter()
        if epoch:
            net.train()
            expanded = np.arange(len(train["rgb"]))
            for subset in np.array_split(rng.permutation(expanded), max(1, len(expanded)//32)):
                rgb,z,obj = batch(train, train["object_mask"], subset, scale, 128)
                actual = torch.as_tensor(train["region"][subset], device="cuda")[:, None].float()
                target = F.interpolate(actual, size=(128, 128), mode="nearest")[:, 0]
                weak = target*4 + (1-target)*torch.where(obj[:, 0].gt(0), .15, .80)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = F.binary_cross_entropy_with_logits(net(torch.cat((rgb,z), dim=1)), target, weight=weak)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        net.eval()
        intersections, truth, guesses = [], [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for subset in np.array_split(np.arange(len(predicted)), max(1, len(predicted)//32)):
                rgb,z,mask = batch(val, predicted, subset, scale, 128)
                guess = net(torch.cat((rgb,z), dim=1)).ge(0) & mask[:, 0].gt(0)
                actual = torch.as_tensor(val["region"][subset], device="cuda")[:, None].float()
                actual = F.interpolate(actual, size=(128, 128), mode="nearest")[:, 0].gt(0)
                intersections.extend((actual & guess).sum(dim=(1,2)).cpu().numpy())
                truth.extend(actual.sum(dim=(1,2)).cpu().numpy())
                guesses.extend(guess.sum(dim=(1,2)).cpu().numpy())
        i,t,g = map(np.asarray, (intersections, truth, guesses))
        row = dict(epoch=epoch, seconds=perf_counter()-start, iou=i.sum()/max(1, (t+g-i).sum()),
                   dice=2*i.sum()/max(1, (t+g).sum()), precision=i.sum()/max(1,g.sum()), recall=i.sum()/max(1,t.sum()))
        metrics.append(row)
        print(f"affordance {row}", flush=True)
        if row["iou"] > best:
            best, patience = row["iou"], 0
            torch.save(dict(model=net.state_dict(), depth_raw_p95=scale), output / "region_best.pt")
            pd.DataFrame(dict(sample_id=val["sample_id"], intersection=i, truth=t, prediction=g)).to_parquet(
                output / "region_development.parquet", index=False)
        else:
            patience += 1
        pd.DataFrame(metrics).to_csv(output / "region_curve.csv", index=False)
        if patience >= 3:
            break


def run(data, previous, output, epochs):
    torch.manual_seed(42)
    train, val = [load_shards(output / "rgbd_cache", role) for role in ("train", "val")]
    location = output / "grasp"
    location.mkdir(exist_ok=True)
    mask = development_masks(data, previous, location, val)
    for case in ("baseline", "expanded", "roi"):
        fit_point(previous, location, train, val, mask, case, 1 if case == "baseline" else epochs)
    region_fit(previous, location, train, val, mask, epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "previous", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", type=int, choices=range(1, 31), default=8)
    run(**vars(parser.parse_args()))
