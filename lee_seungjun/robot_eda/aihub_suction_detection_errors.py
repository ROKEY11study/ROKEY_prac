"""Audit scale-specific misses at a fixed operating point."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
import torch


def run(output, size=512, verified=False):
    base = output / ("yolo_verified_detect_seed42" if verified else "product_detect")
    weights = (base if verified else output / "fit_detect") / "fit/weights/best.pt"
    model = YOLO(weights)
    if verified or size != 512:
        output = output / f"detection_eval_{'verified' if verified else 'pilot'}_{size}"
        (output / "figures").mkdir(parents=True, exist_ok=True)
    source = sorted((base / "images/val").glob("*.jpg"))
    if not source:
        raise FileNotFoundError("No staged validation images")
    rows = []
    pictures = []
    start = perf_counter()
    for item in model.predict(source, imgsz=size, conf=.25, device=0, batch=16, stream=True, verbose=False):
        name = Path(item.path).name
        target = np.loadtxt(base / "labels/val" / f"{Path(name).stem}.txt", ndmin=2)[:, 1:5]
        h, w = item.orig_shape
        lo = target[:, :2] - target[:, 2:] / 2
        hi = target[:, :2] + target[:, 2:] / 2
        truth = np.column_stack((lo, hi)) * [w, h, w, h]
        prediction = item.boxes.xyxy.cpu()
        overlap = box_iou(torch.as_tensor(truth, dtype=torch.float32), prediction).numpy()
        matches = {}
        used = set()
        for index in np.argsort(-item.boxes.conf.cpu().numpy()):
            order = np.argsort(-overlap[:, index])
            for candidate in order:
                if overlap[candidate, index] < .5:
                    break
                if candidate not in matches:
                    matches[candidate] = float(overlap[candidate, index])
                    used.add(index)
                    break
        for index, box in enumerate(truth):
            area = float(np.prod(target[index, 2:]))
            rows.append(dict(name=name, object_index=index, area_fraction=area,
                             area_group="below_1pct" if area < .01 else "1_to_5pct" if area < .05 else "above_5pct",
                             detected=index in matches, best_iou=float(overlap[index].max(initial=0)),
                             matched_iou=matches.get(index), unmatched_predictions=len(prediction) - len(used)))
            if index not in matches and len(pictures) < 8:
                with Image.open(item.path) as image:
                    canvas = image.copy()
                draw = ImageDraw.Draw(canvas)
                for b in prediction.numpy():
                    draw.rectangle(b.tolist(), outline="cyan", width=2)
                draw.rectangle(box.tolist(), outline="yellow", width=3)
                pictures.append((name,index,canvas))
    results = pd.DataFrame(rows)
    results.to_parquet(output / "detection_object_errors.parquet", index=False)
    summary = results.groupby("area_group").detected.agg(objects="size", detected="sum", recall="mean")
    summary.to_csv(output / "detection_scale_recall.csv")
    for name,index,image in pictures:
        image.save(output / "figures" / f"detection_miss_{Path(name).stem}_{index}.jpg")
    print(summary.to_string(), flush=True)
    print(f"Validation images={len(source)}, elapsed_seconds={perf_counter()-start:.2f}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--verified", action="store_true")
    run(**vars(parser.parse_args()))
