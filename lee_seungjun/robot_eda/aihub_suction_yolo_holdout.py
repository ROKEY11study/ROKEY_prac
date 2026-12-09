"""Select the product segmentation checkpoint on Validation and evaluate held work groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from aihub_suction_yolo_scale import stage_archive

SIZES = (5, 10, 25, 50, 100)
ROLES = ("test", "holdout")


def stage_held(root, output, budget):
    columns = ["sample_id", "research_split", "modality", "group_id", "product_class", "CR_code",
               "collection_date", "objects", "width", "height", "rgb_archive_path",
               "rgb_archive_member", "rgb_member_id"]
    source = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=columns)
    product = source.loc[source.modality.eq("product")]
    train_groups = set(product.loc[product.research_split.eq("train"), "group_id"])
    directory = output / "yolo_verified_holdout"
    for role in ROLES:
        destination = directory / role
        for folder in ("images", "labels"):
            (destination / folder).mkdir(parents=True, exist_ok=True)
        available = product.loc[product.research_split.eq(role)]
        sampled = available.sample(frac=1, random_state=407).drop_duplicates("group_id").head(budget).reset_index(drop=True)
        if set(sampled.group_id) & train_groups:
            raise ValueError(f"{role} overlaps product training groups")
        sampled["position"] = sampled.index
        with ThreadPoolExecutor(3) as executor:
            futures = [executor.submit(stage_archive, root, destination, name, chunk)
                       for name, chunk in sampled.groupby("rgb_archive_path", sort=False)]
            positions = {value for future in futures for value in future.result()}
        staged = sampled.loc[sampled.position.isin(positions)].drop(columns="objects")
        staged.to_parquet(destination / "cohort.parquet", index=False)
        print(f"{role}: requested={len(sampled)} staged={len(staged)} groups={staged.group_id.nunique()}", flush=True)
    return directory


def foreground_metrics(model, images, destination):
    import cv2
    import numpy as np

    records = []
    results = model.predict(images, imgsz=512, conf=.25, max_det=50, batch=16, device=0,
                            retina_masks=True, stream=True, verbose=False)
    for prediction in results:
        image_path = Path(prediction.path)
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        # Pilot validation uses images/val and labels/val.
        if not label_path.is_file():
            label_path = image_path.parent.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
        lines = label_path.read_text().splitlines()
        height, width = prediction.orig_shape
        truth = np.zeros((height, width), dtype=np.uint8)
        for line in lines:
            normalized = np.fromstring(line, sep=" ")[1:].reshape(-1, 2)
            points = np.round(normalized * [width - 1, height - 1]).astype(np.int32)
            cv2.fillPoly(truth, [points], 1)
        if prediction.masks is None:
            mask = np.zeros_like(truth, dtype=bool)
        else:
            mask = prediction.masks.data.amax(0).bool().cpu().numpy()
            if mask.shape != truth.shape:
                raise ValueError("Expected masks in the original staged image dimensions")
        intersection = np.count_nonzero(truth & mask)
        total_truth = np.count_nonzero(truth)
        total_prediction = np.count_nonzero(mask)
        union = total_truth + total_prediction - intersection
        records.append(dict(file=image_path.name, position=int(image_path.stem), objects=len(lines),
                            mask_iou=intersection / union,
                            mask_dice=2 * intersection / (total_truth + total_prediction),
                            intersection=intersection, union=union, truth_pixels=total_truth,
                            predicted_pixels=total_prediction))
    scores = pd.DataFrame(records)
    if len(scores) != len(images):
        raise ValueError("Evaluation did not return every staged image")
    scores = scores.assign(crowding=scores.objects.map(lambda count: "1-3" if count <= 3 else "4+"))
    cohort_path = destination / "cohort.parquet"
    if cohort_path.is_file():
        info = pd.read_parquet(cohort_path, columns=["position","group_id","product_class","CR_code"])
        scores = scores.merge(info, on="position", validate="one_to_one")
    scores.to_parquet(destination / "foreground_scores.parquet", index=False)
    result = []
    for axis in ("crowding", "product_class", "CR_code"):
        if axis not in scores:
            continue
        for value, group in scores.groupby(axis):
            result.append(dict(axis=axis, value=value, images=len(group), mean_iou=group.mask_iou.mean(),
                               mean_dice=group.mask_dice.mean()))
    pd.DataFrame(result).to_csv(destination / "foreground_cohorts.csv", index=False)
    if "group_id" in scores and not scores.group_id.is_unique:
        raise ValueError("Bootstrap requires one image per evaluation group")
    draws = np.random.default_rng(42).integers(0, len(scores), size=(3000, len(scores)))
    interval = np.quantile(scores.mask_iou.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
    return dict(mean_foreground_iou=scores.mask_iou.mean(), mean_foreground_dice=scores.mask_dice.mean(),
                micro_foreground_iou=scores.intersection.sum()/scores.union.sum(),
                mean_foreground_iou_ci95_low=interval[0], mean_foreground_iou_ci95_high=interval[1])


def evaluate(output, directory):
    from ultralytics import YOLO

    scale = output / "yolo_verified_scale"
    reference = scale / "train_005pct"
    validation_images = (reference / "val.txt").read_text()
    training_hint = reference / "train.txt"
    rows = []
    for percent in SIZES:
        candidate = scale / f"train_{percent:03}pct"
        checkpoint = candidate / "fit/weights/best.pt"
        if not checkpoint.is_file() or len(pd.read_csv(candidate / "fit/results.csv")) != 3:
            raise RuntimeError(f"Training is incomplete: {candidate}")
        if (candidate / "val.txt").read_text() != validation_images:
            raise ValueError("Candidate validation lists differ")
        result = YOLO(checkpoint).val(data=str(candidate / "dataset.yaml"), split="val",
                                      imgsz=512, batch=16, plots=False, workers=4, device=0,
                                      project=str(directory), name=f"val_{percent:03}pct", exist_ok=True)
        stats = json.loads((candidate / "staging.json").read_text())
        rows.append(dict(size_pct=percent, train_groups=stats["staged"], checkpoint=str(checkpoint),
                         **{key: float(value) for key, value in result.results_dict.items()}))
    validation = pd.DataFrame(rows)
    validation.to_csv(directory / "validation_by_scale.csv", index=False)
    validation.to_parquet(directory / "validation_by_scale.parquet", index=False)
    # Break exact ties in favor of the smaller training set.
    ranked = validation.sort_values(["metrics/mAP50-95(M)", "size_pct"], ascending=[False, True])
    selected = ranked.iloc[0]
    checkpoint = Path(selected.checkpoint)
    (directory / "selection.json").write_text(json.dumps(dict(
        size_pct=int(selected.size_pct), train_groups=int(selected.train_groups), checkpoint=str(checkpoint),
        validation_mask_map=float(selected["metrics/mAP50-95(M)"]), criterion="validation_mask_map50_95"
    ), indent=2)+"\n")
    model = YOLO(checkpoint)
    held_results = []
    for role in ROLES:
        destination = directory / role
        cohort = pd.read_parquet(destination / "cohort.parquet")
        config = destination / "dataset.yaml"
        config.write_text(json.dumps(dict(path=str(destination), train=str(training_hint),
                                          val="images", names=["product"])))
        metrics = model.val(data=str(config), split="val", imgsz=512, batch=16, plots=True, workers=4, device=0,
                            project=str(directory), name=f"selected_{role}", exist_ok=True)
        mask_scores = foreground_metrics(model, sorted((destination / "images").glob("*.jpg")), destination)
        held_results.append(dict(role=role, groups=cohort.group_id.nunique(), size_pct=int(selected.size_pct),
                                 **mask_scores,
                                 **{key: float(value) for key, value in metrics.results_dict.items()}))
    held = pd.DataFrame(held_results)
    held.to_csv(directory / "held_metrics.csv", index=False)
    held.to_parquet(directory / "held_metrics.parquet", index=False)
    print(held.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    directory = stage_held(args.root, args.output, args.budget)
    if not args.stage_only:
        evaluate(args.output, directory)
