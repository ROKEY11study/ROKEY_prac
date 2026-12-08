"""Cache frozen ResNet embeddings from full images and predicted RobotArm ROIs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.ops import roi_align
from ultralytics import YOLO, settings


class Frames(Dataset):
    def __init__(self, paths, root, size):
        self.paths = list(paths)
        self.root = root
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            image = image.convert("RGB")
            ratio = self.size / max(image.size)
            dimensions = tuple(round(length * ratio) for length in image.size)
            scaled = image.resize(dimensions, Image.Resampling.BILINEAR)
            left = (self.size - dimensions[0]) // 2
            top = (self.size - dimensions[1]) // 2
            canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
            canvas.paste(scaled, (left, top))
            whole = image.resize((224, 224), Image.Resampling.BILINEAR)
        bounds = torch.tensor([left, top, left + dimensions[0], top + dimensions[1]])
        return torch.from_numpy(np.array(canvas)).permute(2, 0, 1), (
            torch.from_numpy(np.array(whole)).permute(2, 0, 1)), bounds


def load_backbones(weights):
    nets = {}
    for name, filename in (("resnet18", "resnet18-f37072fd.pth"),
                           ("resnet50", "resnet50-11ad3fa6.pth")):
        path = weights / filename
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(filename.split("-")[1][:-4]):
            raise ValueError(f"Pretrained weights failed hash check: {path}")
        net = getattr(models, name)()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        net.fc = nn.Identity()
        nets[name] = net.eval().cuda().to(memory_format=torch.channels_last)
    return nets


def embed(loader, detector, backbones):
    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    buffer = {}
    for canvas, whole, bounds in loader:
        canvas = canvas.cuda(non_blocking=True).float().div_(255)
        whole = whole.cuda(non_blocking=True).float().div_(255)
        bounds = bounds.cuda(non_blocking=True)
        found = detector.predict(canvas, conf=.25, classes=[0], max_det=1, device=0,
                                 quantize=16, verbose=False)
        boxes = torch.stack([result.boxes.xyxy[0] if len(result.boxes) else bound
                             for result, bound in zip(found, bounds)]).float()
        boxes[:, :2] = torch.maximum(boxes[:, :2], bounds[:, :2])
        boxes[:, 2:] = torch.minimum(boxes[:, 2:], bounds[:, 2:])
        present = torch.tensor([bool(len(result.boxes)) for result in found], device="cuda")
        present &= ((boxes[:, 2:] - boxes[:, :2]) >= 2).all(dim=1)
        boxes = torch.where(present[:, None], boxes, bounds.float())
        ids = torch.arange(len(whole), device="cuda", dtype=boxes.dtype).unsqueeze(1)
        roi = roi_align(canvas, torch.cat((ids, boxes), dim=1), (224, 224),
                        sampling_ratio=1, aligned=True)
        roi = torch.where(present[:, None, None, None], roi, whole)
        tensor = torch.cat((whole, roi))
        tensor = ((tensor - mean) / std).contiguous(memory_format=torch.channels_last)
        for name, net in backbones.items():
            with torch.autocast("cuda", torch.float16):
                full_vectors, roi_vectors = net(tensor).half().cpu().numpy().reshape(
                    2, len(whole), -1)
            for tag, value in (("full", full_vectors), ("roi", roi_vectors)):
                buffer.setdefault(f"{name}_{tag}", []).append(value)
        buffer.setdefault("roi_detected", []).append(present.cpu().numpy())
        buffer.setdefault("roi_xyxy_letterbox", []).append(boxes.cpu().numpy())
    return {key: np.concatenate(parts) for key, parts in buffer.items()}


def loader(frames, root, size, batch, workers):
    return DataLoader(Frames(frames["image_path"], root, size), batch_size=batch,
                      num_workers=workers, pin_memory=True, shuffle=False)


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    settings.update({"sync": False})
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    frames = pd.read_parquet(args.manifest)
    frames = frames[frames["role"].isin(args.roles)].reset_index(drop=True)
    if frames.empty:
        raise ValueError("No frames for requested roles")
    spec = {"schema_version": 1, "pytorch": str(torch.__version__),
            "cuda": torch.version.cuda, "detector_sha256": hashlib.sha256(args.detector.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "resnet_weights_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in sorted(args.weights.glob("resnet*.pth"))},
            "roles": args.roles, "size": args.size, "shard": args.shard, "roi_conf": .25,
            "embedding": "FP16, full 224x224 resize and ROIAlign with full image fallback"}
    config = args.output / "configuration.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Cache configuration mismatch")
    config.write_text(json.dumps(spec, indent=2) + "\n")
    detector = YOLO(str(args.detector))
    nets = load_backbones(args.weights)
    probes = []
    if args.batch == 0:
        # Probe the actual detector and both frozen backbones before the full pass.
        for batch, workers in [(16, 4), (32, 4), (48, 4), (32, 8)]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sample = frames.iloc[:batch * 4]
            tic = monotonic()
            try:
                embed(loader(sample, args.root, args.size, batch, workers), detector, nets)
                torch.cuda.synchronize()
            except torch.OutOfMemoryError:
                probes.append({"batch": batch, "workers": workers, "status": "OOM"})
                continue
            probes.append({"batch": batch, "workers": workers,
                           "frames_per_second": len(sample) / (monotonic() - tic),
                           "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20})
        best = max((row for row in probes if "frames_per_second" in row and
                    row["peak_reserved_mib"] < 13_500), key=lambda row: row["frames_per_second"])
        batch, workers = best["batch"], best["workers"]
    else:
        batch, workers = args.batch, args.workers
    torch.cuda.reset_peak_memory_stats()
    started_pass = monotonic()
    processed = 0
    for offset in range(0, len(frames), args.shard):
        shard = frames.iloc[offset:offset + args.shard]
        identities = shard["frame_id"].to_numpy(dtype=str)
        path = args.output / f"{offset:07d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as existing:
                if not np.array_equal(existing["frame_id"], identities):
                    raise ValueError(f"Cache identities mismatch: {path}")
            continue
        arrays = embed(loader(shard, args.root, args.size, batch, workers), detector, nets)
        with path.with_suffix(".partial").open("wb") as target:
            np.savez(target, frame_id=identities, **arrays)
        path.with_suffix(".partial").rename(path)
        processed += len(shard)
        print(f"Cached {offset + len(shard)}/{len(frames)}", flush=True)
    seconds = monotonic() - started_pass
    (args.output / "summary.json").write_text(json.dumps(
        dict(rows=len(frames), processed=processed, cache_seconds=seconds,
             frames_per_second=processed / max(seconds, 1e-6),
             seconds=monotonic() - start, peak_cuda_mib=torch.cuda.max_memory_reserved() / 2**20,
             probes=probes, batch=batch, workers=workers), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "root", "detector", "weights", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--shard", type=int, default=4096)
    parser.add_argument("--roles", nargs="+", choices=["train", "val", "test"],
                        default=["train", "val"])
    run(parser.parse_args())
