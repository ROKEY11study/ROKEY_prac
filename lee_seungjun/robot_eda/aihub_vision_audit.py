"""Build a path manifest and audit extracted AI Hub image annotations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
import hashlib
import io
import json
import math
from pathlib import Path
import re
from time import monotonic

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from aihub_matching import match_files, nfc

JOINTS = tuple(f"j{i}" for i in range(1, 7))
COUNTS = {"Training": 161213, "Validation": 20151}
PATH_SCHEMA = pa.schema([(name, pa.string()) for name in
                         ("official_split", "image_path", "json_path", "match_method")])
AUDIT_SCHEMA = pa.schema([
    *PATH_SCHEMA,
    *[(name, pa.string()) for name in (
        "image_id", "video_id", "time_raw", "time_key", "behavior", "object_name",
        "speed", "trajectory", "jpg_sha256", "pixel_sha256", "json_sha256",
        "annotation_sha256",
    )],
    *[(name, pa.int32()) for name in ("width", "height")],
    *[(name, pa.float64()) for name in JOINTS],
    ("object_classes", pa.list_(pa.string())),
    ("issues", pa.list_(pa.string())),
])


def create_manifest(root):
    rows = []
    for split, count in COUNTS.items():
        locations = sorted(root.glob(f"**/1.데이터/{split}"))
        if len(locations) != 1:
            raise ValueError(f"Expected one {split} directory, found {locations}")
        location = locations[0]
        images = sorted((location / "01.원천데이터").rglob("*.jpg"))
        annotations = sorted((location / "02.라벨링데이터").rglob("*.json"))
        if (len(images), len(annotations)) != (count, count):
            raise ValueError(f"{split}: JPG={len(images)}, JSON={len(annotations)}")
        rows.extend(dict(official_split=split, image_path=str(pair.image.relative_to(root)),
                         json_path=str(pair.annotation.relative_to(root)), match_method=pair.method)
                    for pair in match_files(images, annotations))
    return rows


def sha(data):
    return hashlib.sha256(data).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def parse_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"JSON float exceeds finite range: {value}")
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def audit(row, root):
    result = {**row, "issues": [], "object_classes": []}
    issues = result["issues"]
    profile = Counter()
    image = Path(row["image_path"])
    try:
        raw = (root / image).read_bytes()
        result["jpg_sha256"] = sha(raw)
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as decoded:
            decoded.load()
            width, height = decoded.size
            result.update(width=width, height=height)
            profile[f"dimensions/{width}x{height}/{decoded.mode}"] += 1
            pixels = hashlib.sha256(f"RGB:{width}x{height}:".encode())
            pixels.update(decoded.convert("RGB").tobytes())
            result["pixel_sha256"] = pixels.hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError):
        issues.append("jpeg_decode_error")

    try:
        raw = (root / row["json_path"]).read_bytes()
        result["json_sha256"] = sha(raw)
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object,
                          parse_constant=reject_constant, parse_float=parse_float)
        if not isinstance(data, dict):
            raise ValueError("JSON root must be an object")
    except (OSError, ValueError):
        issues.append("json_parse_error")
        return result, profile

    for key, value in data.items():
        profile[f"root/{key}/{type(value).__name__}"] += 1
    for key, field in (("image_file_name", "image_id"), ("object_name", "object_name"),
                       ("robot_behaviors", "behavior"), ("robot_speed", "speed"),
                       ("robot_trajectory", "trajectory")):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            result[field] = nfc(value)
        else:
            issues.append(f"missing_or_invalid_{field}")
    if result.get("image_id") != nfc(image.name):
        issues.append("image_name_mismatch")
    key = data.get("data_key")
    if not isinstance(key, dict):
        key = {}
    video = key.get("video")
    if isinstance(video, str) and video.strip():
        result["video_id"] = nfc(video)
    expected_video = re.sub(r"_img_\d+$", "", nfc(image.stem)) + ".mp4"
    if result.get("video_id") != expected_video:
        issues.append("video_name_mismatch")
    time = key.get("time")
    profile[f"time_type/{type(time).__name__}"] += 1
    result["time_raw"] = str(time) if time is not None else None
    try:
        timestamp = Decimal(str(time))
        if not timestamp.is_finite() or timestamp < 0 or not math.isfinite(float(timestamp)):
            raise InvalidOperation
        result["time_key"] = str(timestamp.normalize()) if timestamp else "0"
    except (InvalidOperation, OverflowError):
        issues.append("invalid_time")

    joints = data.get("robot_joint_value")
    if isinstance(joints, dict):
        for name, value in joints.items():
            profile[f"joint/{name}/{type(value).__name__}"] += 1
        result.update({name: joints[name] for name in JOINTS if finite(joints.get(name))})
    if not all(name in result for name in JOINTS):
        issues.append("invalid_joint_vector")

    objects = data.get("objects")
    if not isinstance(objects, list):
        issues.append("invalid_objects")
        objects = []
    profile[f"instances_per_frame/{len(objects)}"] += 1
    ids = set()
    for obj in objects:
        if not isinstance(obj, dict):
            issues.append("invalid_instance")
            continue
        for name, value in obj.items():
            profile[f"instance/{name}/{type(value).__name__}"] += 1
        label = obj.get("class_name")
        kind = obj.get("annotation_type")
        if isinstance(label, str) and label.strip():
            result["object_classes"].append(label)
            profile[f"class/{label}/{kind}"] += 1
        else:
            issues.append("invalid_instance_class")
        instance_id = obj.get("id")
        if type(instance_id) is not int or instance_id in ids:
            issues.append("invalid_or_repeated_instance_id")
        else:
            ids.add(instance_id)

        points = obj.get("segmentation_points")
        if kind != "polygon":
            continue
        if (not isinstance(points, list) or len(points) < 6 or len(points) % 2
                or not all(map(finite, points))):
            issues.append("invalid_polygon_coordinates")
            continue
        xs, ys = points[::2], points[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        if x1 >= x2 or y1 >= y2:
            issues.append("degenerate_polygon_box")
        elif "width" in result:
            if 0 <= x1 < x2 < result["width"] and 0 <= y1 < y2 < result["height"]:
                profile[f"valid_polygon_box/{label}"] += 1
            else:
                issues.append("polygon_box_outside_image")

    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    result["annotation_sha256"] = sha(canonical.encode())
    return result, profile


def run(root, out, workers):
    start = monotonic()
    started = datetime.now(timezone.utc).isoformat()
    rows = create_manifest(root)
    out.mkdir(parents=True, exist_ok=False)
    path_table = pa.Table.from_pylist(rows, schema=PATH_SCHEMA)
    path_table = path_table.replace_schema_metadata(
        {"dataset_root": str(root), "schema_version": "1"})
    pq.write_table(path_table, out / "pairs.parquet")
    print(Counter((row["official_split"], row["match_method"]) for row in rows), flush=True)
    profile = Counter()
    issues = Counter()
    issues_by_split = {split: Counter() for split in COUNTS}
    process_row = partial(audit, root=root)
    with ProcessPoolExecutor(max_workers=workers) as pool, pq.ParquetWriter(
        out / "frame_audit.parquet.partial", AUDIT_SCHEMA
    ) as writer:
        for offset in range(0, len(rows), 1024):
            batch = []
            for result, counts in pool.map(process_row, rows[offset:offset + 1024], chunksize=16):
                profile.update(counts)
                issues.update(set(result["issues"]))
                issues_by_split[result["official_split"]].update(set(result["issues"]))
                batch.append(result)
            writer.write_table(pa.Table.from_pylist(batch, schema=AUDIT_SCHEMA))
            if offset % (1024 * 10) == 0:
                print(f"Audited {offset + len(batch)}/{len(rows)}", flush=True)
    (out / "frame_audit.parquet.partial").rename(out / "frame_audit.parquet")
    summary = dict(started_utc=started, seconds=round(monotonic() - start, 2),
                   dataset_root=str(root), workers=workers, frames=len(rows),
                   matches={f"{split}/{method}": count for (split, method), count in
                            Counter((row["official_split"], row["match_method"]) for row in rows).items()},
                   issues=issues, issues_by_official_split=issues_by_split, profile=profile,
                   finished_utc=datetime.now(timezone.utc).isoformat())
    (out / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.output.resolve(), args.workers)
