"""Expand the 7th-phase semantic detector within a bounded development protocol."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd
from ultralytics import YOLO

from aihub_suction_yolo import object_labels
from aihub_suction_yolo_holdout import stage_archive


def choose_validation(previous, frame):
    used = set()
    references = (
        "yolo_verified_detect_seed42/staged_instances.parquet",
        "yolo_verified_segment_seed42/staged_instances.parquet",
        "affordance_verified/affordance_group_scores.parquet",
    )
    for path in references:
        rows = pd.read_parquet(previous / path, columns=["group_id"])
        used.update(rows.group_id)
    previously_seen = previous / "mask_fusion_verified/val_inputs.npz"
    if previously_seen.is_file():
        import numpy as np

        with np.load(previously_seen, allow_pickle=False) as inputs:
            used.update(inputs["group"].astype(str))
    available = frame.loc[frame.research_split.eq("val") & ~frame.group_id.isin(used)]
    balanced = available.sample(frac=1, random_state=408).drop_duplicates("group_id").copy()
    balanced["round"] = balanced.groupby("product_class").cumcount()
    return balanced.sort_values("round", kind="stable").head(1000).drop(columns="round").assign(
        position=range(1000))


def stage(data, previous, output):
    run = output / "semantic_expanded"
    run.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(run).free < 51 * 2**30:
        raise RuntimeError("The staging reserve is 51 GiB to keep 50 GiB free during work")
    scale = previous / "yolo_verified_scale"
    baseline = previous / "product_taxonomy"
    source_names = json.loads((baseline / "dataset.yaml").read_text())["names"]
    names = dict(zip(source_names, range(len(source_names))))
    columns = ["sample_id", "group_id", "research_split", "product_class", "objects", "width", "height",
               "rgb_archive_path", "rgb_archive_member", "rgb_member_id"]
    frame = pd.read_parquet(previous / "manifest_rgbd_verified.parquet", columns=columns,
                            filters=[("modality", "=", "product")])
    ids = pd.read_parquet(scale / "train_025pct/training_cohort.parquet", columns=["sample_id", "position"])
    fit = ids.merge(frame, on="sample_id", validate="one_to_one")
    val = choose_validation(previous, frame)
    if len(fit) != 40274 or not fit.research_split.eq("train").all() or set(fit.group_id) & set(val.group_id):
        raise ValueError("Unexpected training cohort or train/development overlap")
    raw_validation = run / "staged_validation"
    for kind in ("images", "labels"):
        (raw_validation / kind).mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(stage_archive, data, raw_validation, archive, rows)
                 for archive, rows in val.groupby("rgb_archive_path", sort=False)]
        ready = {position for result in tasks for position in result.result()}
    val = val.loc[val.position.isin(ready)]
    all_counts = []
    for role, rows, source in (("train", fit, scale / "shared_train/images"),
                                ("val", val, raw_validation / "images")):
        images, labels = run / "images" / role, run / "labels" / role
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        completed = []
        counts = {i: 0 for i in names.values()}
        for row in rows.itertuples(index=False):
            records = [fields for fields, _ in object_labels(row.objects, row.width, row.height, names, "detect", True)]
            if not records:
                continue
            for fields in records:
                counts[fields[0]] += 1
            image = images / f"{row.position:06}.jpg"
            original = source / image.name
            if not original.is_file():
                raise FileNotFoundError(original)
            if not image.is_symlink():
                image.symlink_to(original)
            label = labels / image.with_suffix(".txt").name
            if not label.is_file():
                label.write_text("".join(f"{line[0]} " + " ".join(f"{x:.7f}" for x in line[1:]) + "\n"
                                         for line in records))
            completed.append(row.position)
        active = rows.loc[rows.position.isin(completed), ["sample_id", "group_id", "product_class", "position"]]
        active.to_parquet(run / f"{role}_cohort.parquet", index=False)
        if role == "train" and any(n == 0 for n in counts.values()):
            raise ValueError("The expanded training set must support all class IDs")
        all_counts.extend(dict(role=role, class_id=i, name=source_names[i], instances=n) for i, n in counts.items())
        print(f"{role}: {len(active)} frames; {sum(counts.values())} instances", flush=True)
    pd.DataFrame(all_counts).to_csv(run / "class_counts.csv", index=False)
    config = run / "dataset.yaml"
    config.write_text(json.dumps(dict(path=str(run), train="images/train", val="images/val", names=source_names),
                                 ensure_ascii=False))
    return run, config


def main(data, previous, output, epochs, stage_only):
    run = output / "semantic_expanded"
    if epochs < 1 or epochs > 30:
        raise ValueError("The initial budget must be 1–30 epochs")
    run, config = stage(data, previous, output)
    if stage_only:
        return
    history = run / "fit/results.csv"
    last = run / "fit/weights/last.pt"
    if (run / "training_complete.json").is_file():
        return
    if last.is_file() and history.is_file():
        YOLO(last).train(resume=True)
    else:
        source = previous / "product_taxonomy/fit/weights/best.pt"
        model = YOLO(source)
        expected = json.loads(config.read_text())["names"]
        if [model.names[i] for i in range(len(expected))] != expected:
            raise ValueError("The warm-start class-ID mapping changed")
        model.train(data=str(config), project=str(run), name="fit", exist_ok=True, task="detect", epochs=epochs,
                    patience=4, imgsz=512, batch=16, workers=4, seed=42, amp=True, device=0)
    (run / "training_complete.json").write_text(json.dumps(dict(requested_epochs=epochs,
        observed_epochs=len(pd.read_csv(history)), weights="fit/weights/best.pt", selection_split="development")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "previous", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--stage-only", action="store_true")
    main(**vars(parser.parse_args()))
