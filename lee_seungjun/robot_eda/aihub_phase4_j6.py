"""Matched ROI pose loss screening with j6-specific outputs."""
import argparse
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch.nn import functional as F

from aihub_cnn_finetune import Transfer, spatial
from aihub_state_pairs import JOINTS


def run(source, followup, weights, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source / "full_data/frames.parquet")
    pixel = followup / "cnn_full/pixels"
    images = np.load(pixel / "pixels.npy", mmap_mode="r")
    if not np.array_equal(np.load(pixel / "ids.npy"), frame.frame_id.to_numpy(str)):
        raise ValueError("Pixel cache order differs from manifest")
    bits, boxes, found = spatial(source / "full_embedding", frame)
    pose = followup / "cnn_full/pose"
    scaler = joblib.load(pose / "joint_scaler.joblib")
    actual = frame[JOINTS].to_numpy(np.float32)
    q = scaler.transform(actual)
    train = np.random.default_rng(42).choice(np.flatnonzero(frame.role.eq("train")), 8192, replace=False)
    val = np.flatnonzero(frame.role.eq("val"))
    test = np.flatnonzero(frame.role.eq("test"))

    def batch(idx):
        return (torch.from_numpy(images[idx].copy()).cuda().permute(0, 3, 1, 2),
                torch.from_numpy(np.unpackbits(bits[idx], axis=1).reshape(-1, 1, 80, 80)).cuda(),
                torch.from_numpy(boxes[idx]).cuda(), torch.from_numpy(found[idx]).cuda(),
                torch.from_numpy(q[idx]).cuda())

    def measure(model, idx, mode, role, elapsed):
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            p = np.concatenate([model(*batch(block)).float().cpu().numpy() for block in np.array_split(idx, 100)])
        p = scaler.inverse_transform(p)
        error = np.abs(actual[idx] - p)
        return [dict(candidate=mode, role=role, joint=joint, seconds=elapsed,
                     mae=e.mean(), rmse=np.sqrt(np.square(e).mean()), p95=np.quantile(e, .95),
                     p99=np.quantile(e, .99), r2=r2_score(actual[idx, k], p[:, k]),
                     peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)
                for k, joint in enumerate(JOINTS) for e in [error[:, k]]]

    rows = []
    candidates = ("reference", "mse", "mae", "huber", "smooth_l1", "weighted_huber", "j6_only")
    for mode in candidates:
        start = monotonic()
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        model = Transfer("resnet18", "partial", "roi", "pose", 6, weights).cuda()
        model.load_state_dict(torch.load(pose / "resnet18_partial_roi_42/best.pt",
                                         weights_only=True, map_location="cpu"))
        path = output / f"{mode}.pt"
        if path.exists():
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        elif mode != "reference":
            model.train()
            optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-5)
            amp = torch.amp.GradScaler("cuda")
            weight = torch.tensor([1., 1., 1., 1., 1., 3.], device="cuda")
            for idx in np.array_split(train, 128):
                args = batch(idx)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.float16):
                    p = model(*args)
                    expect = args[-1]
                    if mode == "mse":
                        loss = F.mse_loss(p, expect)
                    elif mode in ("mae", "j6_only"):
                        loss = F.l1_loss(p[:, -1], expect[:, -1]) if mode == "j6_only" else F.l1_loss(p, expect)
                    elif mode == "smooth_l1":
                        loss = F.smooth_l1_loss(p, expect, beta=.5)
                    else:
                        loss = (F.huber_loss(p, expect, delta=1., reduction="none")
                                * (weight if mode == "weighted_huber" else 1.)).mean()
                amp.scale(loss).backward()
                amp.step(optimizer)
                amp.update()
            pending = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=amp.state_dict()), pending)
            pending.replace(path)
        metrics = measure(model, val, mode, "val", monotonic()-start)
        rows.extend(metrics)
        print(metrics[-1], flush=True)
    winner = min((x for x in rows if x["joint"] == "j6"), key=lambda x: x["mae"])["candidate"]
    chosen = pose / "resnet18_partial_roi_42/best.pt" if winner == "reference" else output / f"{winner}.pt"
    state = torch.load(chosen, weights_only=True, map_location="cpu")
    model.load_state_dict(state if winner == "reference" else state["model"])
    rows.extend(measure(model, test, winner, "historical_test", 0.))
    result = pd.DataFrame(rows)
    result.to_csv(output / "j6.csv", index=False)
    result.to_parquet(output / "j6.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "followup", "weights", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
