"""Select the product classifier on the isolated development cohort, then score Holdout once."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch
from ultralytics import YOLO

from aihub_suction_phase8_roi import build, normalize, normalized_crop
from aihub_suction_taxonomy_evaluate import (IOU_LEVELS, ap_by_class, greedy_matches, pairwise_iou, rates,
                                            truth_for_scene)


THRESHOLDS = (.10, .15, .20, .25, .30, .40)


def cohort(previous, output, role):
    frozen = previous / "product_taxonomy"
    if role == "holdout":
        rows = pd.read_parquet(frozen / "held/cohort.parquet").query("scored_image")
        images = frozen / "held/images"
    else:
        run = output / "semantic_expanded"
        rows = pd.read_parquet(run / "val_cohort.parquet")
        fields = ["sample_id", "objects", "width", "height"]
        manifest = pd.read_parquet(previous / "manifest_rgbd_verified.parquet", columns=fields,
                                   filters=[("modality", "=", "product"), ("research_split", "=", "val")])
        rows = rows.merge(manifest, on="sample_id", validate="one_to_one")
        images = run / "images/val"
    return rows.set_index("position"), images


def roi_predictions(network, image, boxes, confidence):
    if not len(boxes):
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    patches = torch.stack([normalized_crop(image, box) for box in boxes]).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        scores, labels = network(normalize(patches)).float().softmax(1).max(1)
    return labels.cpu().numpy(), scores.cpu().numpy() * confidence


def candidates(previous, output):
    return {
        "phase7_multiclass": (previous / "product_taxonomy/fit/weights/best.pt", None),
        "expanded_multiclass": (output / "semantic_expanded/fit/weights/best.pt", None),
        "localization_roi": (previous / "yolo_verified_scale/train_100pct/fit/weights/best.pt",
                             output / "product_roi/best.pt"),
    }


@torch.inference_mode()
def prepare_scores(name, paths, names, rows, images, folder):
    cached = folder / f"{name}_predictions.parquet"
    if cached.is_file():
        predictions = pd.read_parquet(cached)
        if set(predictions.position) != set(rows.index):
            raise ValueError("Prediction cache does not match the frozen evaluation cohort")
        return predictions
    localization_path, roi_path = paths
    detector = YOLO(localization_path)
    roi = None
    if roi_path:
        roi = build(names).eval()
        saved = torch.load(roi_path, map_location="cpu", weights_only=True)
        if saved["names"] != names:
            raise ValueError("ROI checkpoint class IDs changed")
        roi.load_state_dict(saved["model"])
    elif [detector.names[i] for i in range(len(names))] != names:
        raise ValueError("YOLO checkpoint class IDs changed")
    paths = [images / f"{position:06}.jpg" for position in rows.index]
    scores = []
    started = perf_counter()
    for i in range(0, len(paths), 8):
        batch = paths[i:i+8]
        result = detector.predict(batch, imgsz=512, device=0, conf=.001, max_det=100, quantize=16, verbose=False)
        for sample in result:
            score = sample.boxes.conf.cpu().numpy()
            boxes = sample.boxes.xyxyn.cpu().numpy()
            if roi is not None:
                labels, score = roi_predictions(roi, Image.fromarray(sample.orig_img[:, :, ::-1]),
                                                sample.boxes.xyxy.cpu().numpy(), score)
            else:
                labels = sample.boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(-score, kind="stable")
            scores.append(dict(position=int(Path(sample.path).stem), boxes=boxes[order].tolist(),
                               labels=labels[order].tolist(), scores=score[order].tolist()))
    filled = pd.DataFrame(scores)
    if len(filled) != len(rows) or set(filled.position) != set(rows.index):
        raise ValueError("Evaluation returned missing or duplicated scenes")
    filled.to_parquet(cached, index=False)
    print(f"{name}: {len(filled)} images in {perf_counter()-started:.1f}s", flush=True)
    return filled


def match_all(rows, predictions, names):
    mapped = dict(zip(names, range(len(names))))
    scene = rows.join(predictions.set_index("position"), validate="one_to_one")
    positive = np.zeros(len(names), dtype=int)
    images = np.zeros(len(names), dtype=int)
    cache = []
    for record in scene.itertuples():
        targets, truth, _, _ = truth_for_scene(record, mapped)
        images[truth[0]] += 1
        positive[truth[0]] += len(truth)
        labels = np.asarray(record.labels, dtype=int)
        score = np.asarray(record.scores, dtype=float)
        boxes = np.stack(record.boxes).astype(float) if len(record.boxes) else np.empty((0, 4))
        ious = pairwise_iou(boxes, targets)
        same_class = ious * (labels[:, None] == truth[None, :])
        detected = np.column_stack([greedy_matches(same_class, threshold) >= 0 for threshold in IOU_LEVELS])
        cache.append((labels, score, detected, ious, truth))
    labels, scores, detections = (np.concatenate([record[i] for record in cache]) for i in range(3))
    return labels, scores, detections, positive, images, cache


def report(names, matched, confidence):
    labels, scores, detected, positive, images, _ = matched
    accepted = scores >= confidence
    classes = np.flatnonzero(positive)
    rows = []
    for cls in classes:
        cls_prediction = labels == cls
        predicted = accepted & cls_prediction
        tp = int(detected[predicted, 0].sum())
        fp = int(predicted.sum()) - tp
        fn = int(positive[cls]) - tp
        ap = ap_by_class(detected[cls_prediction], scores[cls_prediction], int(positive[cls]))
        rows.append(dict(class_id=cls, product=names[cls], support=int(positive[cls]), images=int(images[cls]),
                         tp=tp, fp=fp, fn=fn, **rates(tp, fp, fn), ap50=ap[0], ap50_95=ap.mean()))
    table = pd.DataFrame(rows)
    outside = int((accepted & (positive[labels] == 0)).sum())
    micro = rates(int(table.tp.sum()), int(table.fp.sum())+outside, int(table.fn.sum()))
    summary = dict(confidence=confidence, classes=len(classes), support=int(positive.sum()), inference_unsupported=outside,
                   macro_f1=table.f1.mean(), micro_f1=micro["f1"], weighted_f1=np.average(table.f1, weights=table.support),
                   zero_f1=int(table.f1.eq(0).sum()), map50=table.ap50.mean(), map50_95=table.ap50_95.mean())
    return table, summary


def confusion(names, matched, confidence):
    matrix = np.zeros((len(names)+1,)*2, dtype=np.int64)
    for labels, score, _, overlap, truth in matched[-1]:
        active = score >= confidence
        linked = greedy_matches(overlap[active], .50)
        for label, paired in zip(labels[active], linked):
            matrix[truth[paired] if paired >= 0 else -1, label] += 1
        matrix[truth[0], -1] += len(truth) - (linked >= 0).sum()
    labels = [*names, "<background>"]
    return pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("observed")


def run(previous, output, role):
    paths = candidates(previous, output)
    rows, images = cohort(previous, output, role)
    names = json.loads((previous / "product_taxonomy/dataset.yaml").read_text())["names"]
    target = output / "product_selection"
    selection_file = target / "selected.json"
    if role == "holdout":
        winner = json.loads(selection_file.read_text())
        methods = ["phase7_multiclass", winner["method"]] if winner["method"] != "phase7_multiclass" else [winner["method"]]
    else:
        methods = list(paths)
    folder = target / role
    folder.mkdir(parents=True, exist_ok=True)
    score_rows = []
    for name in methods:
        evaluated = match_all(rows, prepare_scores(name, paths[name], names, rows, images, folder), names)
        thresholds = THRESHOLDS if role == "development" else (.25,) if name == "phase7_multiclass" else (winner["confidence"],)
        if role == "holdout" and name == winner["method"] == "phase7_multiclass" and winner["confidence"] != .25:
            thresholds = (.25, winner["confidence"])
        for threshold in thresholds:
            detail, metric = report(names, evaluated, threshold)
            score_rows.append(dict(method=name, **metric))
            if role == "holdout":
                key = f"{name}_{threshold:.2f}"
                detail.to_csv(folder / f"{key}_per_product.csv", index=False)
                detail.to_parquet(folder / f"{key}_per_product.parquet", index=False)
                confusion(names, evaluated, threshold).to_csv(folder / f"{key}_confusion.csv")
    summary = pd.DataFrame(score_rows).sort_values(["macro_f1", "map50_95", "confidence"], ascending=[False, False, True])
    summary.to_csv(folder / "metrics.csv", index=False)
    summary.to_parquet(folder / "metrics.parquet", index=False)
    if role == "development":
        best = summary.iloc[0].to_dict()
        best.update(selected_on="development", checkpoint=[str(p) for p in paths[best["method"]] if p])
        selection_file.write_text(json.dumps(best, ensure_ascii=False, indent=2)+"\n")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--role", choices=("development", "holdout"), default="development")
    run(**vars(parser.parse_args()))
