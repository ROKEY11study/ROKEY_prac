"""Run the semantic detection pilot on the same images as the verified box baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

from aihub_suction_yolo import object_labels


def stage(output):
    reference = output / "yolo_verified_detect_seed42"
    destination = output / "yolo_verified_multiclass"
    sample = pd.read_parquet(reference / "staged_instances.parquet").drop_duplicates(["split", "staged_name"])
    source = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=["sample_id", "objects", "width", "height"])
    joined = sample.merge(source, on="sample_id", validate="one_to_one")
    if len(joined) != len(sample):
        raise ValueError("Each verified pilot image must have a unique source label")
    train_objects = joined.loc[joined.split.eq("train"), "objects"].map(json.loads)
    classes = sorted({obj["class_name"] for items in train_objects for obj in items})
    mapping = dict(zip(classes, range(len(classes))))
    stats = []
    for row in joined.itertuples(index=False):
        image = destination / "images" / row.split / row.staged_name
        label = destination / "labels" / row.split / Path(row.staged_name).with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if not image.is_symlink():
            image.symlink_to(reference / "images" / row.split / row.staged_name)
        labels = [values for values, _ in object_labels(row.objects, row.width, row.height, mapping, "detect", True)]
        label.write_text("".join(f"{a[0]} " + " ".join(f"{x:.7f}" for x in a[1:]) + "\n" for a in labels))
        stats.append(dict(role=row.split, group_id=row.group_id, labels=len(labels),
                          unknown_instances=sum(obj["class_name"] not in mapping for obj in json.loads(row.objects))))
    cohort = pd.DataFrame(stats)
    cohort.to_parquet(destination / "label_coverage.parquet", index=False)
    config = destination / "dataset.yaml"
    config.write_text(json.dumps(dict(path=str(destination), train="images/train", val="images/val", names=classes),
                                 ensure_ascii=False))
    return destination, config


def run(output, weights):
    destination, config = stage(output)
    baseline = output / "yolo_verified_detect_seed42/fit/weights/best.pt"
    best = destination / "fit/weights/best.pt"
    if not best.is_file():
        YOLO(weights).train(data=str(config), project=str(destination), name="fit", exist_ok=True,
                            task="detect", epochs=3, imgsz=512, batch=16, workers=4, seed=42, amp=True, device=0)
    rows = []
    for name, checkpoint, data in (("class_agnostic", baseline, output / "yolo_verified_detect_seed42/dataset.yaml"),
                                   ("multiclass", best, config)):
        results = YOLO(checkpoint).val(data=str(data), imgsz=512, batch=16, workers=4, device=0, plots=True,
                                       project=str(destination), name=f"eval_{name}", exist_ok=True)
        rows.append(dict(mode=name, map50=results.box.map50, map50_95=results.box.map,
                         precision=results.box.mp, recall=results.box.mr, latency_ms=results.speed["inference"]))
        if name == "multiclass":
            indices = results.box.ap_class_index.astype(int)
            class_stats = pd.DataFrame(dict(class_id=indices, class_name=[results.names[i] for i in indices],
                                            precision=results.box.p, recall=results.box.r, ap50=results.box.ap50,
                                            ap50_95=results.box.ap, objects=np.asarray(results.nt_per_class)[indices]))
            denominator = class_stats.precision + class_stats.recall
            class_stats["f1"] = 2 * class_stats.precision * class_stats.recall / denominator.where(denominator.gt(0), 1)
            class_stats.to_csv(destination / "class_ap.csv", index=False)
            class_stats.to_parquet(destination / "class_ap.parquet", index=False)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(destination / "comparison.csv", index=False)
    comparison.to_parquet(destination / "comparison.parquet", index=False)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    run(**vars(parser.parse_args()))
