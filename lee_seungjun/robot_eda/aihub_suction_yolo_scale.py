"""Stage nested sizes from the verified product split and fit one segmentation candidate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import fcntl
from pathlib import Path
import shutil
from time import perf_counter
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from aihub_suction_yolo import object_labels

GIB = 2**30


def require_space(path):
    if shutil.disk_usage(path).free < 51 * GIB:
        raise RuntimeError("Stop staging before crossing the 50 GiB storage reserve")


def stage_archive(root, dest, archive_path, subset):
    require_space(dest)
    with ZipFile(root / archive_path, metadata_encoding="cp866") as archive:
        members = archive.infolist()
        completed = []
        for row in subset.sort_values("rgb_member_id").itertuples(index=False):
            image = dest / "images" / f"{row.position:06}.jpg"
            label = dest / "labels" / f"{row.position:06}.txt"
            if label.is_file() and image.is_file():
                completed.append(row.position)
                continue
            labels = [entry for entry, _ in object_labels(row.objects, row.width, row.height,
                                                          {"product": 0}, "segment", False)]
            if not labels:
                continue
            member = members[int(row.rgb_member_id)]
            if member.filename != row.rgb_archive_member:
                raise ValueError(f"Source ZIP changed for {row.sample_id}")
            with Image.open(BytesIO(archive.read(member))) as original:
                rgb = original.convert("RGB")
                rgb.thumbnail((640, 640), Image.Resampling.BILINEAR)
                pending_image = image.with_suffix(".tmp")
                rgb.save(pending_image, format="JPEG", quality=95)
                pending_image.replace(image)
            pending_label = label.with_suffix(".tmp")
            pending_label.write_text("".join(
                f"{item[0]} " + " ".join(f"{n:.7f}" for n in item[1:]) + "\n" for item in labels
            ))
            pending_label.replace(label)
            completed.append(row.position)
    return completed


def run(root, output, weights, percent, epochs, workers, stage_only):
    started = perf_counter()
    source = output / "manifest_rgbd_verified.parquet"
    if not (output / "rgbd_final_audit.json").is_file():
        raise FileNotFoundError("The final RGB-D audit is required")
    frame = pd.read_parquet(source, columns=["sample_id", "research_split", "modality", "group_id",
                                               "objects", "width", "height", "rgb_archive_path",
                                               "rgb_archive_member", "rgb_member_id"])
    candidate = frame.loc[frame.modality.eq("product") & frame.research_split.eq("train")]
    ordered = candidate.sample(frac=1, random_state=42).drop_duplicates("group_id").reset_index(drop=True)
    selected = ordered.head((len(ordered) * percent + 99) // 100).copy()
    selected["position"] = selected.index
    verified_val = output / "yolo_verified_segment_seed42"
    val_records = pd.read_parquet(verified_val / "staged_instances.parquet").query("split == 'val'")
    val_files = [verified_val / "images/val" / name for name in sorted(val_records.staged_name.unique())]
    if not val_files or not all(path.is_file() for path in val_files):
        raise ValueError("The fixed validation images are unavailable")
    if set(selected.group_id) & set(val_records.group_id):
        raise ValueError("Staging would overlap training and validation work groups")
    base = output / "yolo_verified_scale"
    stage = base / "shared_train"
    result = base / f"train_{percent:03}pct"
    for path in (stage / "images", stage / "labels", result):
        path.mkdir(parents=True, exist_ok=True)
    require_space(stage)
    with (stage / ".staging.lock").open("a") as reservation:
        fcntl.flock(reservation, fcntl.LOCK_EX)
        with ThreadPoolExecutor(workers) as pool:
            completed = set()
            batches = list(selected.groupby("rgb_archive_path", sort=False))
            # Bound resumable work to one archive per worker at a time.
            for begin in range(0, len(batches), workers):
                interval = batches[begin:begin + workers]
                futures = [pool.submit(stage_archive, root, stage, path, chunk) for path, chunk in interval]
                for future in futures:
                    completed.update(future.result())
    ready = selected.loc[selected.position.isin(completed), ["sample_id", "group_id", "position"]]
    if ready.empty:
        raise ValueError("No valid segmentation polygons in the selected training data")
    ready.to_parquet(result / "training_cohort.parquet", index=False)
    train_list = result / "train.txt"
    val_list = result / "val.txt"
    train_list.write_text("".join(f"{stage / 'images' / f'{position:06}.jpg'}\n" for position in ready.position))
    val_list.write_text("".join(f"{path}\n" for path in val_files))
    config = result / "dataset.yaml"
    config.write_text(json.dumps(dict(path=str(result), train=str(train_list), val=str(val_list), names=["product"])))
    stage_stats = dict(eligible_groups=len(ordered), requested=len(selected), staged=len(ready),
                       excluded_missing_polygons=len(selected)-len(ready), fixed_val=len(val_files),
                       staging_seconds=perf_counter()-started, free_gib=shutil.disk_usage(stage).free / GIB,
                       percent=percent, seed=42)
    (result / "staging.json").write_text(json.dumps(stage_stats, indent=2)+"\n")
    print(stage_stats, flush=True)
    if stage_only:
        return

    from ultralytics import YOLO

    history = result / "fit/results.csv"
    if history.is_file() and len(pd.read_csv(history)) >= epochs and (result / "fit/weights/best.pt").is_file():
        return
    last = result / "fit/weights/last.pt"
    if last.is_file() and history.is_file():
        YOLO(last).train(resume=True)
    else:
        YOLO(weights).train(data=str(config), project=str(result), name="fit", exist_ok=True,
                            task="segment", epochs=epochs, imgsz=512, batch=16, workers=4,
                            seed=42, amp=True, plots=True, device=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--percent", type=int, choices=(5, 10, 25, 50, 100), required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage-only", action="store_true")
    run(**vars(parser.parse_args()))
