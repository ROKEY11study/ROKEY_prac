"""Prepare immutable-source RobotArm detections and paired behavior cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def pilot_groups(frames, target, rng):
    videos = frames["video_id"].unique()
    # Include rare behavior groups while sampling the rest at the video level.
    selected = set()
    for _, group in frames.groupby("behavior"):
        candidates = group["video_id"].unique()
        selected.update(rng.choice(candidates, size=min(len(candidates), target // 48),
                                   replace=False))
    remaining = rng.permutation([video for video in videos if video not in selected])
    group_sizes = frames.groupby("video_id").size()
    total = sum(group_sizes[video] for video in selected)
    for video in remaining:
        if total >= target:
            break
        selected.add(video)
        total += group_sizes[video]
    return frames[frames["video_id"].isin(selected)]


def materialize(row, root, out, segment):
    frame_id, role, image, annotation, width, height = row
    source = root / image
    with source.open("rb") as stream:
        stream.seek(-2, 2)
        if stream.read() != b"\xff\xd9":
            raise ValueError(f"JPEG missing final EOI; to protect the source, link refused: {source}")
    data = json.loads((root / annotation).read_text(encoding="utf-8-sig"))
    obj, = data["objects"]
    if obj["class_name"] != "RobotArm" or obj["annotation_type"] != "polygon":
        raise ValueError(f"Unexpected object class or shape: {annotation}")
    points = obj["segmentation_points"]
    xs, ys = points[::2], points[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    if not (0 <= x1 < x2 < width and 0 <= y1 < y2 < height):
        raise ValueError(f"Invalid RobotArm box: {annotation}")
    xywh = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)
    if segment:
        if len(points) < 6 or len(points) % 2:
            raise ValueError(f"Invalid polygon: {annotation}")
        coordinates = [point / (width if i % 2 == 0 else height)
                       for i, point in enumerate(points)]
    else:
        coordinates = xywh
    (out / "labels" / role / f"{frame_id}.txt").write_text(
        "0 " + " ".join(f"{value:.9f}" for value in coordinates) + "\n", encoding="ascii")
    (out / "images" / role / f"{frame_id}.jpg").symlink_to(source)


def prepare(source_manifest, root, out, pilot, workers, segment=False):
    frame = pd.read_parquet(source_manifest)
    valid = (frame["split"].notna() & frame["pixel_sha256"].notna()
             & frame["image_reference_matches"] & frame["video_reference_matches"]
             & ~frame["issues"].map(lambda flags: "degenerate_polygon_box" in flags))
    frame = frame[valid].copy()
    if frame.groupby("video_id")["split"].nunique().gt(1).any():
        raise ValueError("Cross-split video")
    frame["frame_id"] = frame.index.map(lambda key: f"{key:06d}")
    if pilot:
        rng = np.random.default_rng(42)
        frame = pd.concat([pilot_groups(frame[frame["split"].eq(role)], cap, rng)
                           for role, cap in (("Training", 2048), ("Validation", 640))])
    frame["role"] = frame["split"].map({"Training": "train", "Validation": "val", "Test": "test"})
    out.mkdir(parents=True, exist_ok=False)
    for role in frame["role"].unique():
        for kind in ("images", "labels"):
            (out / kind / role).mkdir(parents=True)
    fields = ["frame_id", "role", "image_path", "json_path", "width", "height"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(partial(materialize, root=root, out=out, segment=segment),
                          frame[fields].itertuples(index=False, name=None), chunksize=64):
            pass
    frame.to_parquet(out / "frames.parquet", index=False)
    spec = dict(path=str(out), train="images/train", val="images/val", names={0: "RobotArm"})
    if not pilot:
        spec["test"] = "images/test"
    (out / "dataset.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    print(frame.groupby(["role", "behavior"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--segment", action="store_true")
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    prepare(args.manifest, args.root.resolve(), args.output.resolve(), args.pilot, args.workers, args.segment)
