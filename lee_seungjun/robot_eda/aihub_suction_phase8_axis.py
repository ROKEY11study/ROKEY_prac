"""Expand the existing PointNet axis estimator and compare two neighborhood settings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aihub_suction_pointnet import SurfacePointNet


def load(root, role):
    fields = ("sample_id", "cloud", "cloud_valid", "direction")
    pieces = []
    for path in sorted((root / role).glob("*.npz")):
        with np.load(path, allow_pickle=False) as contents:
            pieces.append({name: contents[name] for name in fields})
    dataset = {name: np.concatenate([piece[name] for piece in pieces]) for name in fields}
    cohort = pd.read_parquet(root / f"{role}_cohort.parquet")
    if not np.array_equal(dataset["sample_id"], cohort.sample_id.to_numpy(dtype=str)):
        raise ValueError(f"Invalid axis cache for {role}")
    return dataset


def angular(pred, target):
    return np.degrees(np.arccos(np.clip(np.abs(np.sum(pred*target, axis=-1)), 0, 1)))


def one_model(network, voxels, support):
    device = next(network.parameters()).device
    voxels = torch.as_tensor(voxels, device=device)
    support = torch.as_tensor(support, device=device)
    return network(voxels, support, None)


def run(previous, output, epochs):
    work = output / "axis"
    work.mkdir(exist_ok=True)
    train, val = (load(output / "rgbd_cache", role) for role in ("train", "val"))
    torch.set_num_threads(2)
    common = val["cloud_valid"].any(-1).all(1)
    if not common.any():
        raise ValueError("No common validation clouds")
    points = val["cloud"][common, 1]
    mask = val["cloud_valid"][common, 1]
    raw = (points * mask[..., None]).transpose(0, 2, 1) @ points
    reference = np.linalg.eigh(raw)[1][:, :, 0]
    truth = val["direction"][common]
    pca_error = angular(reference, truth)
    report = [dict(candidate="pca_23", seed=42, epoch=0, fit=0, validation=len(truth),
                   mean=pca_error.mean(), median=np.median(pca_error), p95=np.quantile(pca_error, .95))]
    for setting, use in (("radius23", np.array([1])), ("multi_radius", np.array([0, 1]))):
        torch.manual_seed(42)
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device is required for phase-eight neural-network training")
        net = SurfacePointNet(False).cuda()
        reference_path = previous / "pointnet_verified/pointnet_42.pt"
        net.load_state_dict(torch.load(reference_path, map_location="cpu", weights_only=True))
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.01)
        rng = np.random.default_rng(42)
        active = np.argwhere(train["cloud_valid"][:, use].any(-1))
        samples, radius = active[:, 0], use[active[:, 1]]
        best, stalled, first = float("inf"), 0, 0
        checkpoint = work / f"{setting}_latest.pt"
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            net.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            first, best, stalled = saved["epoch"] + 1, saved["best"], saved["stalled"]
            report += saved["history"]
        if stalled >= 3:
            continue
        for epoch in range(first, epochs+1):
            if epoch:
                net.train()
                for j in np.array_split(rng.permutation(len(active)), max(1, len(active)//64)):
                    i, r = samples[j], radius[j]
                    prediction = one_model(net, train["cloud"][i, r], train["cloud_valid"][i, r])
                    target = torch.as_tensor(train["direction"][i], device="cuda")
                    loss = 1-(prediction*target).sum(1).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            net.eval()
            with torch.inference_mode():
                axes = np.stack([one_model(net, val["cloud"][common, candidate], val["cloud_valid"][common, candidate]).cpu().numpy()
                                 for candidate in use], axis=1)
            projectors = axes.transpose(0, 2, 1) @ axes / len(use)
            axis = np.linalg.eigh(projectors)[1][:, :, -1]
            error = angular(axis, truth)
            row = dict(candidate=setting, seed=42, epoch=epoch, fit=len(np.unique(samples)), validation=len(truth),
                       mean=error.mean(), median=np.median(error), p95=np.quantile(error, .95))
            report.append(row)
            print(row, flush=True)
            if error.mean() < best:
                best, stalled = error.mean(), 0
                torch.save(dict(model=net.state_dict(), radii=[(15,23)[i] for i in use], epoch=epoch),
                           work / f"{setting}_best.pt")
                pd.DataFrame(dict(sample_id=val["sample_id"][common], pointnet_degrees=error, pca_degrees=pca_error)).to_parquet(
                    work / f"{setting}_development.parquet", index=False)
            else:
                stalled += 1
            history = [{key: value.item() if isinstance(value, np.generic) else value for key, value in r.items()}
                       for r in report if r["candidate"] == setting]
            pending = checkpoint.with_suffix(".tmp")
            torch.save(dict(model=net.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                            best=float(best), stalled=stalled, history=history), pending)
            pending.replace(checkpoint)
            tables = pd.DataFrame(report)
            tables.to_csv(work / "learning_curve.csv", index=False)
            tables.to_parquet(work / "learning_curve.parquet", index=False)
            if stalled >= 3:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, choices=range(1,31), default=14)
    run(**vars(parser.parse_args()))
