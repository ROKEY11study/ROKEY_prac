"""Matched, resumable GPU screening for corruption-specific augmentation."""
import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from aihub_cnn_finetune import PIXELS, Transfer, spatial
from aihub_geometry_followup import group_keys
from aihub_state_pairs import JOINTS
from sklearn.preprocessing import StandardScaler


def perturb(mode, rgb, mask):
    if mode == "clean":
        return rgb, mask
    if mode == "color":
        return (rgb * .65 + 20).clamp(0, 255), mask
    if mode == "noise":
        return (rgb + torch.randn_like(rgb) * 15).clamp(0, 255), mask
    if mode == "blur":
        kernel = rgb.new_tensor([1, 4, 6, 4, 1])
        kernel = (kernel[:, None] * kernel[None, :] / 256).expand(3, 1, 5, 5)
        return F.conv2d(F.pad(rgb, (2, 2, 2, 2), mode="reflect"), kernel, groups=3), mask
    if mode in ("resolution", "multiscale"):
        size = 40 if mode == "resolution" else int(np.random.choice((48, 80, 112)))
        rgb = F.interpolate(F.interpolate(rgb, size=(size, size), mode="area"),
                            size=(PIXELS, PIXELS), mode="bilinear", align_corners=False)
        mask = F.interpolate(F.interpolate(mask.float(), size=(size // 2, size // 2), mode="area"),
                             size=(80, 80), mode="nearest") >= .5
        return rgb, mask
    if mode in ("occlusion", "cutout", "erasing"):
        offset = 27 if mode == "occlusion" else int(np.random.randint(8, 46))
        size = 26 if mode != "erasing" else int(np.random.randint(12, 30))
        rgb = rgb.clone()
        mask = mask.clone()
        rgb[:, :, 2*offset:2*(offset+size), 2*offset:2*(offset+size)] = 114
        mask[:, :, offset:offset+size, offset:offset+size] = 0
        return rgb, mask
    if mode == "background":
        arm = F.interpolate(mask.float(), size=(PIXELS, PIXELS), mode="nearest").bool()
        return torch.where(arm, rgb, torch.where(arm.roll(1, 0), 114, rgb.roll(1, 0))), mask
    raise ValueError(mode)


def run(source, followup, weights, output, holdout=False):
    start = monotonic()
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source / "full_data/frames.parquet")
    images = np.load(followup / "cnn_full/pixels/pixels.npy", mmap_mode="r")
    if not np.array_equal(np.load(followup / "cnn_full/pixels/ids.npy"), frame.frame_id.to_numpy(str)):
        raise ValueError("Pixel cache order differs from manifest")
    bits, boxes, found = spatial(source / "full_embedding", frame)
    lock_dir = followup / "cnn_full/action"
    lock = json.loads((lock_dir / "lock.json").read_text())
    classes = np.array(lock["classes"])
    joints = frame[JOINTS].to_numpy(np.float32)
    train_role = frame.role.eq("train").to_numpy()
    val_role = frame.role.eq("val").to_numpy()
    if holdout:
        held = pd.read_csv(followup / "geometry/holdout_groups.csv", dtype={"value": str})
        cr = group_keys(frame)["CR_code"]
        excluded = cr.isin(held.loc[held.type.eq("CR_code"), "value"]).to_numpy()
        train_role = train_role & ~excluded
        val_role = val_role & excluded
        scaler = StandardScaler().fit(joints[train_role])
        joblib.dump(scaler, output / "joint_scaler.joblib")
    else:
        scaler = joblib.load(lock_dir / "joint_scaler.joblib")
    q = scaler.transform(joints)
    y = pd.Categorical(frame.behavior, categories=classes).codes.astype(np.int64)
    rng = np.random.default_rng(73)
    val = np.sort(rng.choice(np.flatnonzero(val_role), min(3000, val_role.sum()), replace=False))
    train = np.random.default_rng(42).choice(np.flatnonzero(train_role), 12288 if holdout else 6144, replace=False)

    def batch(idx):
        return (torch.from_numpy(images[idx].copy()).cuda().permute(0, 3, 1, 2).float(),
                torch.from_numpy(np.unpackbits(bits[idx], axis=1).reshape(-1, 1, 80, 80)).cuda(),
                torch.from_numpy(boxes[idx]).cuda(), torch.from_numpy(found[idx]).cuda(),
                torch.from_numpy(q[idx]).cuda(), torch.from_numpy(y[idx]).cuda())

    candidates = ("reference", "clean", "color", "noise", "blur", "erasing", "cutout",
                  "occlusion", "background", "resolution", "multiscale", "domain", "mixup", "cutmix")
    if holdout:
        candidates = ("clean", "resolution", "domain")
    probes = ("clean", "occlusion", "resolution", "background")
    results = []
    for mode in candidates:
        record = output / f"{mode}.json"
        if record.exists():
            results.append(json.loads(record.read_text()))
            continue
        began = monotonic()
        torch.manual_seed(42)
        np.random.seed(42)
        torch.cuda.reset_peak_memory_stats()
        name, freeze, view = (lock[key] for key in ("backbone", "freeze", "view"))
        model = Transfer(name, freeze, view, "action", len(classes), weights).cuda()
        if not holdout:
            model.load_state_dict(torch.load(lock_dir / f"{name}_{freeze}_{view}_42/best.pt",
                                             map_location="cpu", weights_only=True))
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4 if holdout else 2e-5)
        amp = torch.amp.GradScaler("cuda")
        if mode != "reference":
            model.train()
            for step, idx in enumerate(np.array_split(np.tile(train, 3 if holdout else 1), len(train) // 64 * (3 if holdout else 1))):
                rgb, mask, box, detect, joint, target = batch(idx)
                selected = ("color", "background", "resolution", "erasing")[step % 4] if mode == "domain" else mode
                if mode == "domain" or (mode not in ("mixup", "cutmix") and step % 2 == 0):
                    rgb, mask = perturb(selected, rgb, mask)
                ratio = 1.
                if mode == "mixup":
                    ratio = .75
                    rgb = ratio*rgb + (1-ratio)*rgb.roll(1, 0)
                    mask = ratio*mask + (1-ratio)*mask.roll(1, 0)
                    joint = ratio*joint + (1-ratio)*joint.roll(1, 0)
                elif mode == "cutmix":
                    ratio = .75
                    rgb[:, :, :80, :80] = rgb.roll(1, 0)[:, :, :80, :80]
                    mask[:, :, :40, :40] = mask.roll(1, 0)[:, :, :40, :40]
                    joint = ratio*joint + (1-ratio)*joint.roll(1, 0)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.float16):
                    logits = model(rgb, mask, box, detect, joint)
                    loss = ratio * F.cross_entropy(logits, target)
                    if ratio != 1.:
                        loss = loss + (1-ratio) * F.cross_entropy(logits, target.roll(1, 0))
                amp.scale(loss).backward()
                amp.step(optimizer)
                amp.update()
        row = dict(candidate=mode, seed=42, val_rows=len(val),
                   train_rows=0 if mode == "reference" else len(train))
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            for probe in probes:
                pred = []
                for idx in np.array_split(val, 32):
                    rgb, mask, box, detect, joint, _ = batch(idx)
                    rgb, mask = perturb(probe, rgb, mask)
                    pred.extend(model(rgb, mask, box, detect, joint).argmax(1).cpu().tolist())
                row[probe] = f1_score(y[val], pred, average="macro")
        row["shift_mean"] = float(np.mean([row[p] for p in probes[1:]]))
        row["seconds"] = monotonic() - began
        row["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
        checkpoint = output / f"{mode}.pt"
        pending = checkpoint.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=amp.state_dict()), pending)
        pending.replace(checkpoint)
        temp_record = record.with_suffix(".tmp")
        temp_record.write_text(json.dumps(row))
        temp_record.replace(record)
        results.append(row)
        print(row, flush=True)
    table = pd.DataFrame(results)
    table.to_csv(output / "augmentation.csv", index=False)
    table.to_parquet(output / "augmentation.parquet", index=False)
    print(f"Elapsed seconds: {monotonic() - start:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "followup", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--holdout", action="store_true")
    run(**vars(parser.parse_args()))
