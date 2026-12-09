"""Stage the complete held product taxonomy using the verified archive manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from aihub_suction_yolo_scale import stage_archive


def run(data, output, workers):
    dest = output / "product_taxonomy" / "held"
    for name in ("images", "labels"):
        (dest / name).mkdir(parents=True, exist_ok=True)
    columns = ["sample_id", "group_id", "product_class", "objects", "width", "height", "rgb_archive_path",
               "rgb_archive_member", "rgb_member_id", "depth_archive_path", "depth_archive_member", "depth_member_id",
               "intrinsics", "box_type"]
    cohort = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=columns,
                             filters=[("modality", "=", "product"), ("research_split", "=", "holdout")]).sort_values("sample_id")
    if len(cohort) != 9778 or cohort.product_class.nunique() != 198 or cohort.group_id.duplicated().any():
        raise ValueError("Expected the frozen 9,778-group, 198-class product holdout")
    cohort = cohort.reset_index(drop=True)
    cohort["position"] = cohort.index
    sampled = output / "yolo_verified_holdout/holdout"
    prior = pd.read_parquet(sampled / "cohort.parquet", columns=["sample_id", "position"]).set_index("sample_id")
    for sample in cohort.loc[cohort.sample_id.isin(prior.index)].itertuples(index=False):
        source = int(prior.loc[sample.sample_id, "position"])
        for name, suffix in (("images", "jpg"), ("labels", "txt")):
            path = dest / name / f"{sample.position:06}.{suffix}"
            existing = sampled / name / f"{source:06}.{suffix}"
            if not path.exists() and existing.is_file():
                path.symlink_to(existing)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(stage_archive, data, dest, archive_path, rows)
                for archive_path, rows in cohort.groupby("rgb_archive_path", sort=False)]
        ready = {position for job in jobs for position in job.result()}
    recorded = cohort.assign(scored_image=cohort.position.isin(ready))
    recorded.to_parquet(dest / "cohort.parquet", index=False)
    if recorded.loc[recorded.scored_image].product_class.nunique() != 198:
        raise ValueError("Image staging must keep all 198 holdout classes represented")
    print(f"staged={len(ready)} of {len(cohort)} held groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
