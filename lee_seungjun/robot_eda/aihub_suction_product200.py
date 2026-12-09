"""Train a semantic box detector on the existing verified 5% image cache."""
import argparse
import json
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from aihub_suction_yolo import object_labels


def setup(output):
    staged = output / "yolo_verified_scale"
    fit = pd.read_parquet(staged / "train_005pct/training_cohort.parquet")
    val_source = output / "yolo_verified_detect_seed42"
    val = pd.read_parquet(val_source / "staged_instances.parquet").query("split == 'val'").drop_duplicates("staged_name")
    manifest = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=["sample_id", "objects", "width", "height"])
    fit = fit.merge(manifest, on="sample_id", validate="one_to_one")
    val = val.merge(manifest, on="sample_id", validate="one_to_one")
    if len(fit) != 8053 or len(val) != 300 or set(fit.group_id) & set(val.group_id):
        raise ValueError("The fixed semantic detector training or validation cohort changed")
    classes = sorted({o["class_name"] for text in fit.objects for o in json.loads(text)})
    if len(classes) != 200:
        raise ValueError("Expected the verified 200-class training taxonomy")
    labels = dict(zip(classes, range(len(classes))))
    work = output / "product_taxonomy"
    for role, frame in (("train", fit), ("val", val)):
        images, target = [work / folder / role for folder in ("images", "labels")]
        images.mkdir(parents=True, exist_ok=True)
        target.mkdir(parents=True, exist_ok=True)
        for example in frame.itertuples(index=False):
            if role == "train":
                path = staged / "shared_train/images" / f"{example.position:06}.jpg"
            else:
                path = val_source / "images/val" / example.staged_name
            if not path.is_file():
                raise FileNotFoundError(path)
            local = images / path.name
            if not local.is_symlink():
                local.symlink_to(path)
            boxes = [item for item, _ in object_labels(example.objects, example.width, example.height, labels,
                                                       "detect", True)]
            (target / path.with_suffix(".txt").name).write_text("".join(
                f"{box[0]} " + " ".join(f"{coordinate:.7f}" for coordinate in box[1:]) + "\n" for box in boxes))
        frame[["sample_id", "group_id"]].to_parquet(work / f"{role}_cohort.parquet", index=False)
    config = work / "dataset.yaml"
    config.write_text(json.dumps(dict(path=str(work), train="images/train", val="images/val", names=classes),
                                 ensure_ascii=False) + "\n")
    return work, config


def train(output, weights, epochs):
    work, config = setup(output)
    last = work / "fit/weights/last.pt"
    if last.is_file():
        current = len(pd.read_csv(work / "fit/results.csv"))
        if current >= epochs:
            return
        YOLO(last).train(resume=True)
    else:
        YOLO(weights).train(data=str(config), project=str(work), name="fit", exist_ok=True, epochs=epochs,
                            imgsz=512, batch=16, workers=4, seed=42, amp=True, task="detect", device=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    train(**vars(parser.parse_args()))
