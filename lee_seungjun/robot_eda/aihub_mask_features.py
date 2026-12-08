"""Cache ResNet18 views with detector ROI and explicit predicted/oracle masks."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from torchvision.ops import roi_align
from ultralytics import YOLO, settings

from aihub_vision_features import Frames

VIEWS = ("rgb", "roi", "mask", "foreground", "rgb_mask", "oracle_mask", "oracle_foreground")


class MaskFrames(Frames):
    def __init__(self, frame, root, dataset, size):
        super().__init__(frame["image_path"], root, size)
        self.labels = [dataset / "labels" / role / f"{key}.txt"
                       for role, key in zip(frame["role"], frame["frame_id"])]

    def __getitem__(self, index):
        canvas, whole, bounds = super().__getitem__(index)
        x0, y0, x1, y1 = bounds.tolist()
        coords = np.fromstring(self.labels[index].read_text(), sep=" ")[1:].reshape(-1, 2)
        points = coords * [x1-x0, y1-y0] + [x0, y0]
        mask = Image.new("L", (self.size, self.size))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in points], fill=1)
        box = torch.tensor([*points.min(axis=0), *points.max(axis=0)]).float()
        return canvas, whole, bounds, torch.from_numpy(np.array(mask)), box


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def crop(x, box, size=224):
    indices = torch.arange(len(x), device=x.device, dtype=x.dtype)[:, None]
    return roi_align(x, torch.cat([indices, box.to(x.dtype)], dim=1), (size, size),
                     sampling_ratio=1, aligned=True)


def box_iou(a, b):
    overlap = (torch.minimum(a[:, 2:], b[:, 2:]) -
               torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(1)
    return overlap / ((a[:, 2:]-a[:, :2]).clamp_min(0).prod(1) +
                      (b[:, 2:]-b[:, :2]).clamp_min(0).prod(1) - overlap).clamp_min(1)


class Extractor:
    def __init__(self, args):
        self.detector = YOLO(str(args.detector))
        self.segmenter = YOLO(str(args.segmenter))
        self.net = resnet18()
        self.net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        self.net.fc = nn.Identity()
        self.net = self.net.eval().cuda().to(memory_format=torch.channels_last)
        self.mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]

    def vector(self, t):
        inp = ((t-self.mean)/self.std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.float16):
            return self.net(inp).half().cpu().numpy()

    def predict(self, model, image):
        return model.predict(image, conf=.25, classes=[0], max_det=1, device=0,
                             quantize=16, verbose=False)

    @torch.inference_mode()
    def batch(self, batch):
        raw, full, bounds, truth, gt_box = (x.cuda(non_blocking=True) for x in batch)
        image = raw.float().div_(255)
        whole = full.float().div_(255)
        detection = self.predict(self.detector, image)
        segmentation = self.predict(self.segmenter, image)
        found = torch.tensor([bool(len(result.boxes)) for result in detection], device="cuda")
        boxes = torch.stack([r.boxes.xyxy[0] if len(r.boxes) else b
                             for r, b in zip(detection, bounds)]).float()
        boxes[:, :2] = torch.maximum(boxes[:, :2], bounds[:, :2])
        boxes[:, 2:] = torch.minimum(boxes[:, 2:], bounds[:, 2:])
        found &= (boxes[:, 2:]-boxes[:, :2]).ge(2).all(dim=1)
        boxes = torch.where(found[:, None], boxes, bounds.float())
        roi = torch.where(found[:, None, None, None], crop(image, boxes), whole)
        predicted = torch.stack([r.masks.data[0].bool() if r.masks is not None
                                 else torch.zeros_like(gt, dtype=torch.bool)
                                 for r, gt in zip(segmentation, truth)])
        truth = truth.bool()
        intersection = (predicted & truth).sum((1, 2))
        union = (predicted | truth).sum((1, 2))
        masks = crop(torch.stack([predicted, truth], dim=1).float(), bounds).ge(.5)
        pg, gt = masks[:, :1].float(), masks[:, 1:].float()
        rgb = self.vector(whole)
        mask = self.vector(pg.expand(-1, 3, -1, -1))
        coarse = F.interpolate(masks.float(), size=(80, 80), mode="nearest").bool().flatten(2)
        box_metric = torch.where(found, box_iou(boxes, gt_box), 0.)
        results = dict(rgb=rgb, roi=self.vector(roi), mask=mask,
                       foreground=self.vector(whole * pg),
                       rgb_mask=np.concatenate([rgb, mask], axis=1),
                       oracle_mask=self.vector(gt.expand(-1, 3, -1, -1)),
                       oracle_foreground=self.vector(whole * gt),
                       detection_iou=box_metric.cpu().numpy(),
                       detection_box=boxes.cpu().numpy(),
                       mask_iou=(intersection / union.clamp_min(1)).cpu().numpy(),
                       detection_found=found.cpu().numpy(),
                       mask_found=predicted.flatten(1).any(1).cpu().numpy(),
                       mask_bits=np.packbits(coarse.cpu().numpy(), axis=2))
        return results


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    settings.update({"sync": False})
    frames = pd.read_parquet(args.dataset / "frames.parquet")
    frames = frames[frames.role.isin(args.roles)].reset_index(drop=True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(schema=2, manifest=sha(args.dataset / "frames.parquet"), detector=sha(args.detector),
                  segmenter=sha(args.segmenter), backbone=sha(args.weights), roles=args.roles,
                  pixels=640, confidence=.25, shard=2048, views=list(VIEWS),
                  torch=str(torch.__version__))
    cfg = args.output / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError("Feature cache configuration differs")
    cfg.write_text(json.dumps(config, indent=2))
    model = Extractor(args)

    def process(ds, batch, workers):
        return [model.batch(b) for b in DataLoader(ds, batch_size=batch, num_workers=workers,
                                                   pin_memory=True, shuffle=False)]

    probes = []
    batch, workers = args.batch, args.workers
    if batch == 0:
        for n, w in ((16, 2), (24, 4), (32, 4), (32, 6)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            take = frames.iloc[:n*4]
            ds = MaskFrames(take, args.root, args.dataset, 640)
            tic = monotonic()
            try:
                process(ds, n, w)
            except torch.OutOfMemoryError:
                probes.append(dict(batch=n, workers=w, state="OOM"))
                continue
            probes.append(dict(batch=n, workers=w, rate=len(ds)/(monotonic()-tic),
                               reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        best = max((r for r in probes if r.get("reserved_mib", 20000)<13000), key=lambda r:r["rate"])
        batch, workers = best["batch"], best["workers"]
    torch.cuda.reset_peak_memory_stats()
    start, processed = monotonic(), 0
    for start_row in range(0, len(frames), config["shard"]):
        frame = frames.iloc[start_row:start_row+config["shard"]]
        ids = frame.frame_id.to_numpy(dtype=str)
        path = args.output / f"{start_row:07d}.npz"
        if path.exists():
            with np.load(path) as saved:
                if not np.array_equal(saved["frame_id"], ids):
                    raise ValueError(f"IDs differ in {path}")
            continue
        chunks = process(MaskFrames(frame, args.root, args.dataset, 640), batch, workers)
        with path.with_suffix(".partial").open("wb") as f:
            np.savez(f, frame_id=ids, **{key:np.concatenate([c[key] for c in chunks])
                                        for key in chunks[0]})
        path.with_suffix(".partial").rename(path)
        processed += len(frame)
        print(f"Cached {start_row+len(frame)}/{len(frames)}", flush=True)
    seconds = monotonic()-start
    (args.output / "summary.json").write_text(json.dumps(
        dict(rows=len(frames), frames_processed=processed, seconds=seconds,
             rate=processed/max(seconds,.001), batch=batch, workers=workers, probes=probes,
             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
             dimensions={name:1024 if name=="rgb_mask" else 512 for name in VIEWS}), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","root","detector","segmenter","weights","output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--batch", type=int, default=0)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--roles", nargs="+", default=["train","val"], choices=["train","val","test"])
    run(cli.parse_args())
