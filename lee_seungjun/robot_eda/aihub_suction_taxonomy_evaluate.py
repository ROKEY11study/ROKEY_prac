"""Evaluate localization and semantic detection on the complete fixed taxonomy holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

from aihub_suction_yolo import object_labels


MIN_SCORE = .001
OPERATING_SCORE = .25
IOU_LEVELS = np.arange(50, 100, 5) / 100
BACKGROUND = "<background>"


def pairwise_iou(boxes, targets):
    corner = np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    origin = np.maximum(boxes[:, None, :2], targets[None, :, :2])
    intersection = np.maximum(corner - origin, 0).prod(axis=-1)
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    truth = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area[:, None] + truth[None, :] - intersection, 1e-10)


def greedy_matches(overlap, threshold):
    """Return one ground truth per prediction in descending score order."""
    chosen = np.full(len(overlap), -1, dtype=int)
    if not overlap.size:
        return chosen
    available = np.ones(overlap.shape[1], dtype=bool)
    possible = np.flatnonzero(overlap.max(axis=1) >= threshold)
    for i in possible:
        if not available.any():
            break
        eligible = np.where(available, overlap[i], -1)
        best = eligible.argmax()
        if eligible[best] >= threshold:
            chosen[i] = best
            available[best] = False
    return chosen


def truth_for_scene(row, names):
    boxes, classes, packages, original_indices = [], [], [], []
    for i, obj in enumerate(json.loads(row.objects)):
        items = list(object_labels(json.dumps([obj]), row.width, row.height, names, "detect", True))
        if not items:
            continue
        (label, cx, cy, w, h), _ = items[0]
        boxes.append([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
        classes.append(label)
        packages.append(obj.get("package_type", "<missing>"))
        original_indices.append(i)
    if not boxes or len(set(classes)) != 1:
        raise ValueError(f"Taxonomy evaluation requires one labeled category per image: {row.sample_id}")
    return np.asarray(boxes), np.asarray(classes), packages, original_indices


def predict(work, checkpoint, name, cohort, names):
    path = work / f"{name}_proposals.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    network = YOLO(checkpoint)
    if name == "multiclass" and dict(network.names) != dict(enumerate(names)):
        raise ValueError("The checkpoint taxonomy differs from its training configuration")
    files = [work / "held" / "images" / f"{i:06}.jpg" for i in cohort.index]
    rows = []
    # A path list is interpreted as one image batch by the predictor loader.
    for start in range(0, len(files), 16):
        batch = files[start:start+16]
        for output in network.predict(batch, imgsz=512, conf=MIN_SCORE, max_det=100, device=0, half=True,
                                      stream=True, verbose=False):
            position = int(Path(output.path).stem)
            boxes = output.boxes.xyxyn.cpu().numpy()
            score = output.boxes.conf.cpu().numpy()
            classes = output.boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(-score, kind="stable")
            rows.append(dict(position=position, boxes=boxes[order].tolist(), scores=score[order].tolist(),
                             classes=classes[order].tolist(), inference_ms=output.speed["inference"]))
        if len(rows) % 2048 == 0:
            print(f"{name}: decoded {len(rows)}/{len(files)} images", flush=True)
    result = pd.DataFrame(rows)
    if len(result) != len(cohort) or set(result.position) != set(cohort.index) or result.position.duplicated().any():
        raise ValueError("Detector output is incomplete")
    result.to_parquet(path, index=False)
    print(f"{name}: {len(result)} images, {sum(map(len, result.scores))} proposals", flush=True)
    return result


def ap_by_class(correct, score, total):
    order = np.argsort(-score, kind="stable")
    if not len(order):
        return np.zeros(len(IOU_LEVELS))
    true = correct[order].cumsum(0)
    recall = true / total
    precision = true / np.arange(1, len(true)+1)[:, None]
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    sampled = []
    for r, p in zip(recall.T, precision.T):
        locations = np.searchsorted(r, np.linspace(0, 1, 101), side="left")
        sampled.append(np.r_[p, 0.][locations].mean())
    return np.asarray(sampled)


def rates(tp, fp, fn):
    return dict(precision=tp / max(1, tp+fp), recall=tp / max(1, tp+fn), f1=2*tp / max(1, 2*tp+fp+fn))


def summarize(work, holdout, results, names, model):
    index = dict(zip(names, range(len(names))))
    confusion = np.zeros((len(names)+1, len(names)+1), dtype=np.int64)
    scene_rows, object_rows, detection_rows = [], [], []
    counts = np.zeros(len(names), dtype=int)
    images = np.zeros(len(names), dtype=int)
    for row in holdout.join(results.set_index("position"), validate="one_to_one").itertuples():
        targets, truth, packages, ordinals = truth_for_scene(row, index)
        images[truth[0]] += 1
        counts[truth[0]] += len(truth)
        score = np.asarray(row.scores, dtype=float)
        boxes = np.stack(row.boxes).astype(float) if len(row.boxes) else np.empty((0, 4))
        inferred = np.full(len(boxes), truth[0]) if model == "class_agnostic" else np.asarray(row.classes, dtype=int)
        overlap = pairwise_iou(boxes, targets)
        valid = overlap * (inferred[:, None] == truth[None])
        correct = np.column_stack([greedy_matches(valid, threshold) >= 0 for threshold in IOU_LEVELS])
        detection_rows.append((inferred, score, correct))
        active = score >= OPERATING_SCORE
        iou = overlap[active]
        predicted = inferred[active]
        if model == "multiclass":
            association = greedy_matches(iou, .5)
            for guess, matched_truth in zip(predicted, association):
                confusion[truth[matched_truth] if matched_truth >= 0 else -1, guess] += 1
            unseen = ~np.isin(np.arange(len(truth)), association[association >= 0])
            confusion[truth[0], -1] += unseen.sum()
        association = greedy_matches(valid[active], .5)
        matched = np.isin(np.arange(len(truth)), association[association >= 0])
        scene_rows.append(dict(position=row.Index, class_name=names[truth[0]], group_id=row.group_id,
                               package=packages[0] if len(set(packages)) == 1 else "<mixed>",
                               tp=int(matched.sum()), fp=int(active.sum()-matched.sum()), fn=int((~matched).sum())))
        object_rows.extend(dict(position=row.Index, ordinal=ordinal, class_name=names[truth[0]],
                                package=package, detected=flag) for ordinal, package, flag in zip(ordinals, packages, matched))

    category, score, correct = (np.concatenate(part) for part in zip(*detection_rows))
    class_rows = []
    for i in np.flatnonzero(counts):
        ids = category == i
        pred_active = ids & (score >= OPERATING_SCORE)
        tp = int(correct[pred_active, 0].sum())
        fp = int(pred_active.sum()) - tp
        fn = int(counts[i]) - tp
        ap = ap_by_class(correct[ids], score[ids], counts[i])
        class_rows.append(dict(class_id=i, product=names[i], images=images[i], objects=counts[i], tp=tp, fp=fp, fn=fn,
                               **rates(tp, fp, fn), ap50=ap[0], ap50_95=ap.mean()))
    products = pd.DataFrame(class_rows)
    if len(products) != 198:
        raise ValueError(f"Expected 198 categories with valid held ground truth, found {len(products)}")
    products.to_csv(work / f"{model}_per_product.csv", index=False)
    products.to_parquet(work / f"{model}_per_product.parquet", index=False)
    products.sort_values(["f1", "recall", "ap50", "product"]).head(10).to_csv(work / f"{model}_lowest10.csv", index=False)
    products.loc[products.objects.ge(20)].sort_values(["f1", "recall", "ap50", "product"]).head(10).to_csv(
        work / f"{model}_lowest10_min20.csv", index=False)
    scenes = pd.DataFrame(scene_rows)
    objects = pd.DataFrame(object_rows)
    scenes.to_parquet(work / f"{model}_scene_counts.parquet", index=False)
    objects.to_parquet(work / f"{model}_object_counts.parquet", index=False)
    if model == "multiclass":
        matrix = pd.DataFrame(confusion, index=[*names, BACKGROUND], columns=[*names, BACKGROUND])
        matrix.rename_axis("true_product").to_csv(work / "multiclass_confusion_matrix.csv")
        matrix.rename_axis("true_product").reset_index().to_parquet(work / "multiclass_confusion_matrix.parquet", index=False)
    outside = (counts[category] == 0) & (score >= OPERATING_SCORE)
    micro = rates(int(products.tp.sum()), int(products.fp.sum()+outside.sum()), int(products.fn.sum()))
    return dict(model=model, classes=len(products), images=len(holdout), objects=int(counts.sum()),
                fixed_confidence=OPERATING_SCORE, min_ap_confidence=MIN_SCORE, **{f"micro_{k}": v for k, v in micro.items()},
                macro_f1=products.f1.mean(), weighted_f1=np.average(products.f1, weights=products.objects),
                map50=products.ap50.mean(), map50_95=products.ap50_95.mean(), outside_taxonomy_predictions=int(outside.sum()))


def run(output):
    work = output / "product_taxonomy"
    names = json.loads((work / "dataset.yaml").read_text())["names"]
    cohort = pd.read_parquet(work / "held/cohort.parquet").set_index("position").query("scored_image")
    paths = {"class_agnostic": output / "yolo_verified_detect_seed42/fit/weights/best.pt",
             "multiclass": work / "fit/weights/best.pt"}
    rows = [summarize(work, cohort, predict(work, path, model, cohort, names), names, model)
            for model, path in paths.items()]
    stats = pd.DataFrame(rows)
    stats.to_csv(work / "aggregate.csv", index=False)
    stats.to_parquet(work / "aggregate.parquet", index=False)
    print(stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
