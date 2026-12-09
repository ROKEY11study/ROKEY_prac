"""Train the one alternative to semantic YOLO: a product ROI classifier."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


SIZE = 128


def normalized_crop(image, xyxy):
    """Return a normalized instance crop with the same image space at fit and inference."""
    x1, y1, x2, y2 = xyxy
    w, h = image.size
    margin_x, margin_y = .08 * (x2-x1), .08 * (y2-y1)
    x1, x2 = max(0, int(x1-margin_x)), min(w, int(np.ceil(x2+margin_x)))
    y1, y2 = max(0, int(y1-margin_y)), min(h, int(np.ceil(y2+margin_y)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Product region has no pixels")
    crop = image.crop((x1, y1, x2, y2))
    resized = ImageOps.pad(crop, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=(114, 114, 114))
    return torch.from_numpy(np.array(resized)).permute(2, 0, 1)


def normalize(rgb):
    mean = rgb.new_tensor([.485, .456, .406], dtype=torch.float32)[None, :, None, None]
    std = rgb.new_tensor([.229, .224, .225], dtype=torch.float32)[None, :, None, None]
    return (rgb.float()/255-mean)/std


class Instances(Dataset):
    def __init__(self, semantic, role, per_class=None):
        source = pd.read_parquet(semantic / f"{role}_cohort.parquet")
        balanced = source.sample(frac=1, random_state=408).groupby("product_class").head(per_class) if per_class else source
        self.records = []
        for row in balanced.itertuples(index=False):
            path = semantic / "images" / role / f"{row.position:06}.jpg"
            labels = semantic / "labels" / role / f"{row.position:06}.txt"
            boxes = np.loadtxt(labels, ndmin=2)
            order = np.argsort(-(boxes[:, 3]*boxes[:, 4]), kind="stable")
            top = order[:1] if role == "train" else order
            for index in top:
                kind, cx, cy, w, h = boxes[index]
                self.records.append((path, int(kind), (cx-w/2, cy-h/2, cx+w/2, cy+h/2)))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label, coords = self.records[index]
        with Image.open(path) as original:
            image = original.convert("RGB")
        width, height = image.size
        box = [a*b for a, b in zip(coords, (width, height, width, height))]
        return normalized_crop(image, box), label


def build(names, weights=None):
    model = resnet18()
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, len(names))
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    return model.cuda()


def run(output, weights, epochs):
    semantic = output / "semantic_expanded"
    work = output / "product_roi"
    work.mkdir(exist_ok=True)
    names = json.loads((semantic / "dataset.yaml").read_text())["names"]
    x = Instances(semantic, "train", per_class=80)
    y = Instances(semantic, "val")
    labels = np.array([r[1] for r in x.records])
    if len(np.unique(labels)) != len(names):
        raise ValueError("Each product must have a training crop")
    fit = DataLoader(x, batch_size=96, shuffle=True, num_workers=4, persistent_workers=True, pin_memory=True)
    validation = DataLoader(y, batch_size=96, shuffle=False, num_workers=4, persistent_workers=True, pin_memory=True)
    pd.DataFrame(dict(class_id=np.arange(len(names)), product=names, roi=np.bincount(labels, minlength=len(names)))).to_csv(
        work / "class_counts.csv", index=False)
    torch.manual_seed(42)
    model = build(names, weights)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0005, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda")
    best, stalled, start_at = -1., 0, 0
    history = []
    checkpoint = work / "latest.pt"
    if checkpoint.is_file():
        archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(archive["model"])
        optimizer.load_state_dict(archive["optimizer"])
        scaler.load_state_dict(archive["scaler"])
        start_at, best, stalled, history = archive["epoch"], archive["best"], archive["stalled"], archive["history"]
    if stalled >= 3:
        return
    for epoch in range(start_at, min(epochs, 30)):
        tick = perf_counter()
        model.eval()
        model.layer4.train()
        model.fc.train()
        for crops, target in fit:
            crops, target = normalize(crops.cuda(non_blocking=True)), target.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = nn.functional.cross_entropy(model(crops), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            predicted, true = [], []
            for crops, target in validation:
                predicted.extend(model(normalize(crops.cuda(non_blocking=True))).argmax(1).cpu().numpy())
                true.extend(target.numpy())
        score = f1_score(true, predicted, labels=np.unique(true), average="macro", zero_division=0)
        history.append(dict(epoch=epoch+1, validation_rois=len(y), train_rois=len(x), val_macro_f1=score,
                            elapsed_seconds=perf_counter()-tick))
        record = dict(model=model.state_dict(), names=names, epoch=epoch+1)
        if score > best:
            best, stalled = score, 0
            torch.save(record, work / "best.pt")
        else:
            stalled += 1
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(dict(**record, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        best=best, stalled=stalled, history=history), temporary)
        temporary.replace(checkpoint)
        pd.DataFrame(history).to_csv(work / "learning_curve.csv", index=False)
        print(history[-1], flush=True)
        if stalled >= 3:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    run(**vars(parser.parse_args()))
