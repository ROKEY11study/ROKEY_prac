"""Verify the final RGB audit and propagate image quarantine to caption derivatives."""
import argparse
import json
from pathlib import Path

import pandas as pd


def run(output):
    indexed = pd.read_parquet(output / "archive_members.parquet", columns=["kind", "archive_path", "member_id"])
    indexed = indexed.loc[indexed.kind.eq(".jpg"), ["archive_path", "member_id"]]
    hashed = pd.read_parquet(output / "rgb_fingerprints.parquet",
                            columns=["archive_path", "member_id", "error"])
    expected = pd.MultiIndex.from_frame(indexed)
    actual = pd.MultiIndex.from_frame(hashed[["archive_path", "member_id"]])
    if not expected.is_unique or not actual.is_unique or len(expected) != len(actual) or not expected.isin(actual).all():
        raise ValueError("Fingerprint coverage differs from the ZIP index")

    frame = pd.read_parquet(output / "manifest_verified.parquet")
    # A held duplicate also makes the rest of its candidate work group unsafe.
    duplicate_reasons = {"held_sha256", "held_pixel_sha256", "held_rgb_crc_size_candidate"}
    duplicate_groups = set(frame.loc[frame.exclusion_reason.isin(duplicate_reasons), "group_id"].dropna())
    group_peers = (frame.group_id.isin(duplicate_groups) & frame.research_split.eq("train")
                   & frame.modality.ne("robot"))
    frame.loc[group_peers, "research_split"] = "quarantine"
    frame.loc[group_peers, "exclusion_reason"] = "candidate_group_of_held_duplicate"
    # Preserve frozen robot training rows and exclude conflicting new evaluation rows.
    robot_train = frame.modality.eq("robot") & frame.frozen_robot_split.eq("train")
    new_held = frame.modality.ne("robot") & frame.research_split.isin(["val", "test", "holdout"])
    holdout_conflicts = pd.Series(False, index=frame.index)
    for key in ("group_id", "sha256", "pixel_sha256"):
        holdout_conflicts |= new_held & frame[key].isin(frame.loc[robot_train, key].dropna())
    frame.loc[holdout_conflicts, "research_split"] = "quarantine"
    frame.loc[holdout_conflicts, "exclusion_reason"] = "frozen_robot_train_overlap"
    links = pd.read_parquet(output / "caption_links.parquet",
                            columns=["sample_id", "linked_sample_ids"])
    roles = frame.set_index("sample_id")["research_split"]
    if not roles.index.is_unique or not links["sample_id"].is_unique:
        raise ValueError("Sample IDs and caption links must be unique")
    captions = frame.loc[frame.modality.eq("caption") & frame.research_split.ne("quarantine"),
                         ["sample_id", "research_split"]]
    targets = captions.merge(links, on="sample_id", how="left", validate="one_to_one")
    targets = targets.explode("linked_sample_ids", ignore_index=True)
    target_roles = targets["linked_sample_ids"].map(roles)
    unresolved = target_roles.isna() | target_roles.ne(targets["research_split"])
    rejected = set(targets.loc[unresolved, "sample_id"])
    affected = frame.sample_id.isin(rejected)
    frame.loc[affected, "research_split"] = "quarantine"
    frame.loc[affected, "exclusion_reason"] = "caption_target_final_split_conflict"

    frozen = frame.modality.eq("robot") & frame.frozen_robot_split.isin(["train", "val", "test"])
    fixed = frame.loc[frozen, "frozen_robot_split"]
    if not frame.loc[frozen, "research_split"].eq(fixed).all():
        raise ValueError("The original robot split was modified")
    held = frame.research_split.isin(["val", "test", "holdout"])
    training = frame.research_split.eq("train") & frame.modality.ne("robot")
    overlaps = {}
    for key in ("group_id", "sha256", "pixel_sha256"):
        overlaps[key] = len(set(frame.loc[held, key].dropna()) & set(frame.loc[training, key].dropna()))
    if any(overlaps.values()) or frame.loc[training, ["sha256", "pixel_sha256"]].isna().any().any():
        raise ValueError(f"Unresolved leakage or missing training fingerprints: {overlaps}")
    pending = output / "manifest_final.tmp"
    frame.to_parquet(pending, index=False)
    pending.replace(output / "manifest_final.parquet")
    summary = frame.groupby(["modality", "research_split", "exclusion_reason"], dropna=False).size()
    summary.rename("rows").reset_index().to_csv(output / "final_split_summary.csv", index=False)
    (output / "final_split_audit.json").write_text(json.dumps(
        dict(indexed_jpg=len(indexed),hashed_jpg=len(hashed),decode_errors=int(hashed.error.notna().sum()),
             frozen_robot_rows=len(fixed),candidate_group_peers_quarantined=int(group_peers.sum()),
             caption_derivatives_quarantined=len(rejected),new_train_vs_held=overlaps,
             new_held_vs_frozen_train_quarantined=int(holdout_conflicts.sum())),
        indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
