"""Summarize all parsed product polygons and robot metadata without unpacking images."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aihub_suction_yolo import polygons


def as_category(value):
    return "<missing>" if pd.isna(value) else str(value)


def geometry(parts, width, height):
    if not np.isfinite([width, height]).all() or min(width, height) <= 0:
        return dict(geometry_status="missing_canvas")
    valid = []
    area = 0.
    outside = False
    invalid_components = 0
    for part in polygons(parts):
        if len(part) < 3 or not np.isfinite(part).all():
            invalid_components += 1
            continue
        unit = part / [width, height]
        outside |= bool(((unit < 0) | (unit > 1)).any())
        x, y = unit.clip(0, 1).T
        component_area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
        if component_area <= 1e-7:
            invalid_components += 1
            continue
        valid.append(np.c_[x, y])
        area += component_area
    result = dict(components=len(valid), invalid_components=invalid_components, outside_canvas=outside)
    if not valid:
        return dict(geometry_status="no_valid_component", **result)
    stacked = np.concatenate(valid)
    lo, hi = stacked.min(0), stacked.max(0)
    return dict(geometry_status="valid", bbox_center_x=(hi[0]+lo[0])/2, bbox_center_y=(hi[1]+lo[1])/2,
                bbox_width=hi[0]-lo[0], bbox_height=hi[1]-lo[1], polygon_area_sum=area, **result)


def products(manifest, out):
    columns = ("sample_id", "research_split", "objects", "object_count", "width", "height",
               "box_type", "product_class", "grasp_success", "camera_id", "CR_code", "collection_date")
    frame = pd.read_parquet(manifest, columns=columns, filters=[("modality", "=", "product")])
    vectors = []
    for row in frame.itertuples(index=False):
        for ordinal, obj in enumerate(json.loads(row.objects) if isinstance(row.objects, str) else []):
            labels = {prop["name"].casefold(): prop.get("value") for prop in obj.get("object_properties") or ()}
            vectors.append(dict(sample_id=row.sample_id, split=as_category(row.research_split), ordinal=ordinal,
                                annotation_type=as_category(obj.get("annotation_type")),
                                class_name=as_category(obj.get("class_name")),
                                package_type=as_category(obj.get("package_type")),
                                occlusion=as_category(labels.get("occlusion")),
                                **geometry(obj.get("segmentation_points"), row.width, row.height)))
    instances = pd.DataFrame(vectors)
    instances.to_parquet(out / "product_instances.parquet", index=False)
    levels = []
    for unit, source, fields in (("instances", instances, ("class_name", "package_type", "occlusion", "geometry_status")),
                                 ("frames", frame, ("box_type", "product_class", "object_count", "grasp_success",
                                                      "camera_id", "CR_code", "collection_date"))):
        for field in fields:
            counts = source[field].map(as_category).value_counts().rename_axis("level").reset_index(name="count")
            levels.append(counts.assign(unit=unit, field=field))
    pd.concat(levels).to_csv(out / "product_categories.csv", index=False)
    values = ["bbox_center_x", "bbox_center_y", "bbox_width", "bbox_height", "polygon_area_sum"]
    rows = []
    for field, source in (("split", instances), ("class_name", instances), ("occlusion", instances)):
        for category, section in source.groupby(field):
            valid = section.loc[section.geometry_status.eq("valid"), values]
            for q, quantiles in valid.quantile([.01, .25, .5, .75, .99]).iterrows():
                rows.append(dict(field=field, category=category, instances=len(section), valid=len(valid), quantile=q,
                                 **quantiles.to_dict()))
    pd.DataFrame(rows).to_csv(out / "product_geometry_quantiles.csv", index=False)
    result = dict(product_rows=len(frame), product_frames_with_objects=int(frame.objects.notna().sum()),
                  instances=len(instances), valid_geometry=int(instances.geometry_status.eq("valid").sum()),
                  outside_canvas=int(instances.outside_canvas.eq(True).sum()),
                  missing_occlusion=int(instances.occlusion.eq("<missing>").sum()),
                  missing_package=int(instances.package_type.eq("<missing>").sum()))
    return result


def robot_and_cameras(manifest, out):
    fields = ["robot_speed", "robot_trajectory", "behavior", "timestamp", "video_id", "product_class",
              "joint_values", "robot_tf", "chessboard_tf"]
    frame = pd.read_parquet(manifest, columns=[*fields, "research_split"], filters=[("modality", "=", "robot")])
    counts = []
    for field in fields:
        value = frame[field].where(frame[field].ne("null"))
        summary = frame.assign(present=value.notna()).groupby("research_split", dropna=False).present.agg(["sum", "size"])
        counts.append(summary.reset_index().assign(field=field))
    pd.concat(counts).rename(columns={"sum": "present", "size": "rows"}).to_csv(out / "robot_field_coverage.csv", index=False)
    group = frame.groupby(["research_split", "robot_speed", "robot_trajectory", "behavior"], dropna=False).size()
    group.rename("count").reset_index().to_csv(out / "robot_behavior_speed_trajectory.csv", index=False)

    cameras = pq.read_table(manifest, columns=["modality", "research_split", "camera_id", "calibration_id", "CR_code",
                                              "collection_date"]).to_pandas()
    levels = cameras.groupby(["modality", "research_split", "camera_id", "calibration_id", "CR_code", "collection_date"],
                             dropna=False).size().rename("count").reset_index()
    levels.to_csv(out / "camera_calibration_groups.csv", index=False)
    camera_summary = cameras.groupby(["modality", "camera_id"], dropna=False).agg(
        frames=("modality", "size"), intrinsic_configs=("calibration_id", "nunique"),
        cr_codes=("CR_code", "nunique"), dates=("collection_date", "nunique")).reset_index()
    camera_summary.to_csv(out / "camera_summary.csv", index=False)
    return dict(robot_rows=len(frame), distinct_robot_videos=int(frame.video_id.nunique()),
                robot_speed_values=frame.robot_speed.value_counts().to_dict(),
                robot_trajectory_values=frame.robot_trajectory.value_counts().to_dict())


def run(root):
    manifest = root / "manifest_rgbd_verified.parquet"
    out = root / "full_eda"
    out.mkdir(exist_ok=True)
    summary = products(manifest, out) | robot_and_cameras(manifest, out)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
