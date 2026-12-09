"""Audit fixed box and mask checkpoints by annotated product and occlusion."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

from aihub_suction_yolo import polygons, valid_polygon


def annotations(row, shape):
    height, width = shape
    masks, boxes, attributes = [], [], []
    for obj in json.loads(row.objects):
        parts = [valid for path in polygons(obj.get("segmentation_points"))
                 if (valid := valid_polygon(path, row.width, row.height)) is not None]
        if not parts:
            continue
        points = np.concatenate(parts) * [width, height]
        boxes.append(np.r_[points.min(0), points.max(0)])
        mask = np.zeros(shape, dtype=np.uint8)
        for part in parts:
            cv2.fillPoly(mask, [np.rint(part * [width-1, height-1]).astype(np.int32)], 1)
        masks.append(mask)
        properties = {p["name"].casefold(): p.get("value") for p in obj.get("object_properties") or ()}
        attributes.append(dict(class_name=obj["class_name"], occlusion=properties.get("occlusion"),
                               package=obj.get("package_type"), area_fraction=mask.mean()))
    return np.array(boxes, dtype=np.float32), np.array(masks), attributes


def match(overlap, confidence):
    matches = {}
    for j in np.argsort(-confidence, kind="stable"):
        for i in np.argsort(-overlap[:, j], kind="stable"):
            if overlap[i, j] < .5:
                break
            if i not in matches:
                matches[i] = j
                break
    return matches


def save_example(result, target, index, matches, path):
    picture = result.orig_img.copy()
    for i, box in enumerate(target):
        a, b = np.rint(box).astype(int).reshape(2, 2)
        color = (0, 255, 255) if i == index else (150, 150, 150) if i in matches else (0, 128, 255)
        cv2.rectangle(picture, a, b, color, 2 if i == index else 1)
    for box in result.boxes.xyxy.cpu().numpy():
        a, b = np.rint(box).astype(int).reshape(2, 2)
        cv2.rectangle(picture, a, b, (255, 255, 0), 1)
    if not cv2.imwrite(str(path), picture):
        raise IOError(f"Cannot write {path}")


def run(output):
    base = output / "yolo_verified_holdout"
    destination = output / "object_audit_verified"
    destination.mkdir(exist_ok=True)
    selected = json.loads((base / "selection.json").read_text())
    paths = {"detect": output / "yolo_verified_detect_seed42/fit/weights/best.pt", "segment": Path(selected["checkpoint"])}
    models = {name: YOLO(path) for name, path in paths.items()}
    columns = ["sample_id", "objects", "width", "height"]
    source = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=columns)
    frames, objects, examples = [], [], []
    illustrated = set()
    for role in ("test", "holdout"):
        cohort = pd.read_parquet(base / role / "cohort.parquet").drop(columns=["width", "height"]).merge(
            source, on="sample_id", validate="one_to_one").set_index("position")
        file_list = [base / role / "images" / f"{i:06}.jpg" for i in sorted(cohort.index)]
        if not all(p.is_file() for p in file_list) or cohort.group_id.duplicated().any():
            raise ValueError("The held cohort must consist of distinct ready groups")
        for task, model in models.items():
            started = perf_counter()
            inference = model.predict(file_list, imgsz=512, conf=.25, device=0, batch=16,
                                      max_det=50, retina_masks=True, stream=True, verbose=False)
            for result in inference:
                meta = cohort.loc[int(Path(result.path).stem)]
                boxes, masks, attributes = annotations(meta, result.orig_shape)
                if not len(boxes):
                    raise ValueError(f"Missing ground truth for staged sample {meta.sample_id}")
                if task == "detect" or not len(result.boxes):
                    overlaps = box_iou(torch.as_tensor(boxes), result.boxes.xyxy.cpu()).numpy()
                else:
                    predicted = result.masks.data.flatten(1).float()
                    truth = torch.as_tensor(masks, device=predicted.device).flatten(1).float()
                    intersection = truth @ predicted.T
                    overlaps = (intersection / (truth.sum(1, keepdim=True) + predicted.sum(1) - intersection).clamp_min(1)).cpu().numpy()
                matches = match(overlaps, result.boxes.conf.cpu().numpy())
                common = dict(role=role, model=task, group_id=meta.group_id, sample_id=meta.sample_id)
                frames.append(dict(**common, product_class=meta.product_class, tp=len(matches), fn=len(boxes)-len(matches),
                                   fp=len(result.boxes)-len(matches), inference_ms=result.speed["inference"]))
                for i, obj in enumerate(attributes):
                    found = i in matches
                    objects.append(dict(**common, **obj, recalled=found, best_iou=overlaps[i].max(initial=0),
                                        matched_iou=overlaps[i, matches[i]] if found else np.nan))
                    key = role, task, obj["occlusion"]
                    if not found and key not in illustrated:
                        file = f"{role}_{task}_occlusion_{obj['occlusion']}.jpg"
                        save_example(result, boxes, i, matches, destination / file)
                        examples.append(dict(**common, **obj, filename=file, best_iou=overlaps[i].max(initial=0)))
                        illustrated.add(key)
            print(f"{role} {task}: {len(file_list)} images, {perf_counter()-started:.2f}s", flush=True)
    frame = pd.DataFrame(frames)
    details = pd.DataFrame(objects)
    frame.to_parquet(destination / "image_scores.parquet", index=False)
    details.to_parquet(destination / "object_scores.parquet", index=False)
    pd.DataFrame(examples).to_csv(destination / "examples.csv", index=False)
    values = frame.groupby(["role", "model", "product_class"], dropna=False).agg(
        images=("sample_id", "size"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
        inference_ms=("inference_ms", "median")).reset_index()
    values["precision"] = values.tp / (values.tp + values.fp).replace(0, np.nan)
    values["recall"] = values.tp / (values.tp + values.fn)
    values["f1"] = 2 * values.tp / (2 * values.tp + values.fp + values.fn)
    values.to_csv(destination / "scene_product_metrics.csv", index=False)
    values.to_parquet(destination / "scene_product_metrics.parquet", index=False)
    rows = []
    for field in ("occlusion", "class_name", "package"):
        stats = details.groupby(["role", "model", field], dropna=False).agg(
            objects=("recalled", "size"), recalled=("recalled", "sum"), recall=("recalled", "mean"),
            median_matched_iou=("matched_iou", "median")).reset_index().rename(columns={field: "value"})
        rows.append(stats.assign(attribute=field))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(destination / "object_recall.csv", index=False)
    table.assign(value=table.value.astype(str)).to_parquet(destination / "object_recall.parquet", index=False)
    print(table.loc[table.attribute.eq("occlusion")].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
