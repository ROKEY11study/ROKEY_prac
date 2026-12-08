"""Rebuild the historical static split and measure cross-split duplicates."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn

from aihub_matching import nfc
from aihub_vision_audit import JOINTS
from create_model_splits import KEYS, create_splits, save_csv

EDA = Path(__file__).resolve().parent


def logical_image_name(filename, video_id):
    """Reconcile the disk name for metadata comparisons, never for path matching."""
    original = nfc(Path(filename).name)
    if video_id == re.sub(r"_img_\d+\.jpg$", ".mp4", original):
        return original
    try:
        recovered = nfc(original.encode("cp866").decode("utf-8"))
    except UnicodeError:
        return original
    if video_id == re.sub(r"_img_\d+\.jpg$", ".mp4", recovered):
        return recovered
    return original


def reproduce(frames, output):
    frames["logical_image_name"] = [logical_image_name(path, video) for path, video in
                                    zip(frames["image_path"], frames["video_id"])]
    frames["image_reference_matches"] = frames["image_id"].eq(frames["logical_image_name"])
    expected_video = frames["logical_image_name"].str.replace(r"_img_\d+\.jpg$", ".mp4", regex=True)
    frames["video_reference_matches"] = frames["video_id"].eq(expected_video)
    frames["source_file"] = frames["logical_image_name"].str.replace(r"\.jpg$", ".json", regex=True)
    if frames[["source_file", "video_id", "time_key"]].isna().any().any():
        raise ValueError("Missing historical frame key")
    if frames.duplicated(["official_split", "source_file"]).any():
        raise ValueError("Repeated source_file within an official split")
    frames["behavior"] = frames["behavior"].fillna("(missing)")
    frames["sort_time"] = frames["time_key"].astype(float)
    frames = frames.sort_values(["video_id", "sort_time", "source_file"])
    training = frames.loc[frames["official_split"].eq("Training")].copy()
    validation = frames.loc[frames["official_split"].eq("Validation")]
    overlap = set(training["video_id"]) & set(validation["video_id"])
    training["used_for_fit"] = (
        ~training["video_id"].isin(overlap)
        & np.isfinite(training[list(JOINTS)]).all(axis=1)
    )
    pca_keys = output / "split_inputs"
    pca_keys.mkdir()
    save_csv(training[[*KEYS, "used_for_fit"]], pca_keys, "training_scores.csv")
    save_csv(validation[KEYS], pca_keys, "validation_scores.csv")
    split_dir = output / "historical_split"
    create_splits(pca_keys, split_dir)

    meta = json.loads((EDA / "behavior_failure_results/input_hashes.json").read_text())
    expected = meta["model_splits/split_manifest.csv"]
    actual = hashlib.sha256((split_dir / "split_manifest.csv").read_bytes()).hexdigest()
    tables = ("split_summary.csv", "class_distribution.csv", "failure_distribution.csv")
    table_match = {name: (split_dir / name).read_bytes() == (EDA / "model_splits" / name).read_bytes()
                   for name in tables}
    assigned = pd.read_csv(split_dir / "split_manifest.csv")
    assigned["official_split"] = assigned["split"].map(
        {"Training": "Training", "Validation": "Validation", "Test": "Validation"})
    joined = frames.merge(assigned, on=["official_split", *KEYS], how="left", validate="one_to_one")
    if joined["split"].notna().sum() != len(assigned):
        raise ValueError("Not all historical split rows joined")
    joined["episode_proxy_id"] = joined["video_id"]
    return joined, {
        "image_reference_mismatches": int((~joined["image_reference_matches"].fillna(False)).sum()),
        "video_reference_mismatches": int((~joined["video_reference_matches"].fillna(False)).sum()),
        "image_disk_names_reconciled": sum(logical != nfc(Path(path).name) for logical, path in
                                           zip(joined["logical_image_name"], joined["image_path"])),
        "historical_manifest_sha256": actual,
        "expected_manifest_sha256": expected,
        "historical_manifest_exact": actual == expected,
        "historical_tables_exact": table_match,
        "official_shared_videos": len(overlap),
        "official_training_rows_excluded_by_video": int(training["video_id"].isin(overlap).sum()),
        "official_training_rows_excluded_by_joint": int(
            (~training["video_id"].isin(overlap) & ~training["used_for_fit"]).sum()),
    }


def duplicate_audit(frames, output):
    frames = frames.assign(content_pair=frames["pixel_sha256"] + ":" + frames["annotation_sha256"])
    report = {}
    evidence = []
    keys = {
        "video_id": ["video_id"],
        "video_time": ["video_id", "time_key"],
        "source_file": ["source_file"],
        "image_id": ["image_id"],
        "jpg_bytes": ["jpg_sha256"],
        "decoded_pixels": ["pixel_sha256"],
        "json_bytes": ["json_sha256"],
        "canonical_json": ["annotation_sha256"],
        "pixels_and_json": ["content_pair"],
        "exact_joint_vector": list(JOINTS),
    }
    for role in ("official_split", "split"):
        candidate = frames.dropna(subset=[role])
        report[role] = {}
        for name, columns in keys.items():
            usable = candidate.dropna(subset=columns)
            stats = usable.groupby(columns, sort=False)[role].agg(rows="size", roles="nunique")
            repeated = stats.loc[stats["rows"].gt(1)]
            cross = repeated.loc[repeated["roles"].gt(1)]
            report[role][name] = {
                "checked_rows": len(usable), "groups": len(repeated),
                "rows_in_groups": int(repeated["rows"].sum()),
                "cross_split_groups": len(cross),
                "cross_split_rows": int(cross["rows"].sum()),
            }
            if not cross.empty:
                hits = usable.merge(cross.reset_index()[columns], on=columns)
                evidence.append(hits[["image_path", "json_path", "official_split", "split"]].assign(
                    comparison=role, check=name))
    if evidence:
        pd.concat(evidence, ignore_index=True).to_parquet(output / "duplicate_evidence.parquet",
                                                        index=False)
    return report


def run(output):
    start = monotonic()
    frames = pq.read_table(output / "frame_audit.parquet").to_pandas()
    joined, result = reproduce(frames, output)
    joined.drop(columns="sort_time").to_parquet(output / "split_frames.parquet", index=False)
    result.update(
        split_rows=joined["split"].dropna().value_counts().to_dict(),
        split_videos=joined.groupby("split")["video_id"].nunique().to_dict(),
        frames_per_video=joined.groupby("video_id").size().value_counts().sort_index().to_dict(),
        split_with_class=joined.explode("object_classes").dropna(
            subset=["split", "object_classes"]).groupby(
            ["split", "object_classes"]).size().unstack(fill_value=0).to_dict(),
        object_names=sorted(joined["object_name"].dropna().unique().tolist()),
        joint_ranges={name: [joined[name].min(), joined[name].max()] for name in JOINTS},
        duplicates=duplicate_audit(joined, output),
        sklearn_version=sklearn.__version__,
        seconds=round(monotonic() - start, 2),
    )
    (output / "split_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not result["historical_manifest_exact"]:
        raise ValueError("Historical hash differs. See split_audit.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
