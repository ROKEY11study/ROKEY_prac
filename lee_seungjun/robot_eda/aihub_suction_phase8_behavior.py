"""Limited fine-tuning for the ordinary and CR-held robot behavior paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from aihub_cnn_finetune import Transfer, spatial
from aihub_geometry_followup import group_keys
from aihub_state_pairs import JOINTS


def summarize(target, vote, names):
    labels = list(range(len(names)))
    p, r, f, n = precision_recall_fscore_support(target, vote, labels=labels, zero_division=0)
    detail = pd.DataFrame(dict(behavior=names, precision=p, recall=r, f1=f, support=n))
    support = detail.support.gt(0)
    normal = support & ~detail.behavior.str.contains("실패")
    return detail, dict(macro_f1=detail.loc[support, "f1"].mean(), normal_f1=detail.loc[normal, "f1"].mean(),
                        samples=len(target))


def state_of(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    return weights.get("model", weights)


def run(root, weights, output, mode, epochs):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    existing = root / "followup/cnn_full/action"
    phase6 = json.loads((root / "phase6/deploy/manifest.json").read_text())
    names = json.loads((existing / "lock.json").read_text())["classes"]
    frame = pd.read_parquet(root / "extension/full_data/frames.parquet")
    pixels = root / "followup/cnn_full/pixels"
    image = np.load(pixels / "pixels.npy", mmap_mode="r")
    if not np.array_equal(np.load(pixels / "ids.npy"), frame.frame_id.to_numpy(dtype=str)):
        raise ValueError("Robot RGB cache order changed")
    masks, boxes, detected = spatial(root / "extension/full_embedding", frame)
    q = frame[JOINTS].to_numpy(np.float32)
    label = pd.Categorical(frame.behavior, categories=names).codes.astype(np.int64)
    if min(label) < 0:
        raise ValueError("Robot behavior labels changed")
    is_train = frame.role.eq("train").to_numpy()
    is_val = frame.role.eq("val").to_numpy()
    cr = group_keys(frame)["CR_code"]
    previous_groups = pd.read_csv(root / "followup/geometry/holdout_groups.csv", dtype={"value": str})
    held_codes = previous_groups.loc[previous_groups.type.eq("CR_code"), "value"].tolist()
    held = cr.isin(held_codes).to_numpy()
    if mode == "cr":
        is_train = is_train & ~held
        is_val = is_val & ~held
        q = StandardScaler().fit(q[is_train]).transform(q)
        original = root / "phase5/domains/mix_random_l1_42.pt"
    else:
        import joblib

        q = joblib.load(existing / "joint_scaler.joblib").transform(q).astype(np.float32)
        original = Path(phase6["behavior_checkpoint"])
    domain = output / f"behavior_{mode}"
    domain.mkdir(exist_ok=True)
    net = Transfer("resnet18", "partial", "joints_rgb_mask", "action", len(names), weights).cuda()
    net.load_state_dict(state_of(original))
    fit = []
    for label_id, name in enumerate(names):
        ids = np.flatnonzero(is_train & (label == label_id))
        fit.extend(rng.choice(ids, size=min(len(ids), 4500 if "실패" not in name else 2500), replace=False))
    fit = np.asarray(fit)
    groups = frame.loc[is_val, "video_id"].drop_duplicates().to_numpy()
    dev_groups = rng.choice(groups, size=min(len(groups), 2400), replace=False)
    dev = np.flatnonzero(is_val & frame.video_id.isin(dev_groups).to_numpy())
    count = np.bincount(label[fit], minlength=len(names))
    weight = torch.as_tensor((count.max()/count).astype(np.float32)**.35, device="cuda").clamp(max=3)
    frame.loc[fit, ["frame_id", "video_id", "behavior"]].to_parquet(domain / "train.parquet", index=False)
    frame.loc[dev, ["frame_id", "video_id", "behavior"]].to_parquet(domain / "development.parquet", index=False)

    def get(indices):
        rgb = torch.from_numpy(image[indices].copy()).cuda().permute(0, 3, 1, 2).float()
        mask = torch.from_numpy(np.unpackbits(masks[indices], axis=1).reshape(-1,1,80,80)).cuda()
        return (rgb, mask, torch.from_numpy(boxes[indices]).cuda(), torch.from_numpy(detected[indices]).cuda(),
                torch.from_numpy(q[indices]).cuda())

    @torch.inference_mode()
    def evaluate(indices):
        net.eval()
        with torch.autocast("cuda", torch.float16):
            guesses = [net(*get(part)).argmax(1).cpu().numpy()
                       for part in np.array_split(indices, max(1, len(indices)//64))]
        answers = np.concatenate(guesses)
        detail, stats = summarize(label[indices], answers, names)
        matrix = confusion_matrix(label[indices], answers, labels=list(range(len(names))))
        return detail, stats, matrix

    for parameter in net.net.layer4.parameters():
        parameter.requires_grad_(False)
    for parameter in net.net.layer4[-1].parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=.00008, weight_decay=.01)
    amp = torch.amp.GradScaler("cuda")

    def mixstyle(_, args, x):
        if not net.training or rng.random() >= .5:
            return x
        n = x.shape[0]//2
        donor = torch.randperm(n, device=x.device)
        donor = torch.cat((donor, donor+n))
        mu = x.mean((2,3), keepdim=True).detach()
        sig = (x.float().var((2,3), keepdim=True, unbiased=False)+1e-6).sqrt().to(x.dtype).detach()
        blend = x.new_tensor(rng.beta(.1, .1, n)).repeat(2).view(-1,1,1,1)
        return (x-mu)/sig*(blend*sig+(1-blend)*sig[donor])+blend*mu+(1-blend)*mu[donor]

    hook = net.net.layer1.register_forward_hook(mixstyle) if mode == "cr" else None
    report = []
    lock = domain / "selected.json"
    base_detail, base_stats, _ = evaluate(dev)
    base_detail.to_csv(domain / "baseline_development_classes.csv", index=False)
    best, selected, stall = base_stats["macro_f1"], 0, 0
    for epoch in range(0 if lock.is_file() else epochs+1):
        if epoch:
            net.train()
            for part in np.array_split(rng.permutation(fit), max(1, len(fit)//64)):
                optimizer.zero_grad(set_to_none=True)
                truth = torch.as_tensor(label[part], device="cuda")
                with torch.autocast("cuda", torch.float16):
                    loss = F.cross_entropy(net(*get(part)), truth, weight=weight)
                amp.scale(loss).backward()
                amp.step(optimizer)
                amp.update()
        detail, metric, _ = evaluate(dev)
        qualifies = metric["normal_f1"] >= base_stats["normal_f1"] - .01
        report.append(dict(epoch=epoch, qualifies=qualifies, **metric))
        if qualifies and metric["macro_f1"] > best:
            best, selected, stall = metric["macro_f1"], epoch, 0
            torch.save(dict(model=net.state_dict(), epoch=epoch, classes=names), domain / "selected.pt")
            detail.to_csv(domain / "selected_development_classes.csv", index=False)
        elif epoch:
            stall += 1
        pd.DataFrame(report).to_csv(domain / "learning_curve.csv", index=False)
        print(report[-1], flush=True)
        if stall >= 3:
            break
    if hook:
        hook.remove()
    if lock.is_file():
        locked = Path(json.loads(lock.read_text())["checkpoint"])
    else:
        locked = (domain / "selected.pt") if selected else original
        lock.write_text(json.dumps(dict(epoch=selected, checkpoint=str(locked), held_CR=held_codes if mode == "cr" else [],
            val_macro_f1=best, baseline_development=base_stats), ensure_ascii=False, indent=2))
    if mode == "cr":
        fixed = np.flatnonzero(frame.role.eq("val").to_numpy() & held)
        results = []
        for name, ckpt in (("baseline", original), ("selected", locked)):
            net.load_state_dict(state_of(ckpt))
            detail, stats, matrix = evaluate(fixed)
            detail.to_csv(domain / f"{name}_historical_cr_classes.csv", index=False)
            pd.DataFrame(matrix, index=names, columns=names).rename_axis("observed").to_csv(
                domain / f"{name}_historical_cr_confusion.csv")
            results.append(dict(candidate=name, **stats))
        pd.DataFrame(results).to_csv(domain / "historical_cr.csv", index=False)
    else:
        audit = np.flatnonzero(frame.role.eq("val").to_numpy() & ~frame.video_id.isin(dev_groups).to_numpy())
        comparison = []
        for name, checkpoint in (("baseline", original), ("selected", locked)):
            net.load_state_dict(state_of(checkpoint))
            detail, stats, matrix = evaluate(audit)
            detail.to_csv(domain / f"{name}_group_audit_classes.csv", index=False)
            pd.DataFrame(matrix, index=names, columns=names).rename_axis("observed").to_csv(
                domain / f"{name}_group_audit_confusion.csv")
            comparison.append(dict(candidate=name, **stats))
        pd.DataFrame(comparison).to_csv(domain / "group_audit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--mode", choices=("ordinary", "cr"), required=True)
    parser.add_argument("--epochs", type=int, choices=range(1,31), default=6)
    run(**vars(parser.parse_args()))
