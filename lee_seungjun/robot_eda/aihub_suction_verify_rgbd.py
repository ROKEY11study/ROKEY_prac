"""Gate RGB-D model samples on native decoding, dimensions and held depth copies."""
import argparse
import json
from pathlib import Path

import pandas as pd


def run(output):
    frame=pd.read_parquet(output/"manifest_final.parquet")
    depth=pd.read_parquet(output/"depth_audit.parquet")
    depth = depth.drop(columns="member_id").rename(columns={
        key: f"depth_{key}" for key in depth.columns if not key.startswith("depth_")
    })
    keys=["depth_archive_path","depth_archive_member"]
    if depth.duplicated(keys).any():
        raise ValueError("Duplicate depth locations")
    frame=frame.merge(depth,on=keys,how="left",validate="many_to_one")
    product=frame.modality.eq("product")
    active=product & frame.research_split.ne("quarantine")
    missing=active & (frame.depth_pixel_sha256.isna() | frame.depth_error.notna())
    dimensions=active & ~missing & (frame.depth_width.ne(frame.width) | frame.depth_height.ne(frame.height))
    held=product & frame.research_split.isin(["val","test","holdout"])
    train=product & frame.research_split.eq("train")
    held_depth=set(frame.loc[held,"depth_pixel_sha256"].dropna())
    cross=train & frame.depth_pixel_sha256.isin(held_depth)
    for mask,reason in ((missing,"depth_decode_invalid"),(dimensions,"rgb_depth_shape_mismatch"),
                        (cross,"held_depth_pixel_duplicate")):
        frame.loc[mask,"research_split"]="quarantine"
        frame.loc[mask,"exclusion_reason"]=reason
    blocked_groups=set(frame.loc[cross,"group_id"].dropna())
    peers=frame.group_id.isin(blocked_groups) & frame.research_split.eq("train") & frame.modality.ne("robot")
    frame.loc[peers,"research_split"]="quarantine"
    frame.loc[peers,"exclusion_reason"]="candidate_group_of_held_depth_duplicate"
    links=pd.read_parquet(output/"caption_links.parquet",columns=["sample_id","linked_sample_ids"])
    quarantined=set(frame.loc[frame.research_split.eq("quarantine"),"sample_id"])
    captions=set(links.loc[links.linked_sample_ids.map(
        lambda ids: any(ref in quarantined for ref in ids)),"sample_id"])
    dependent=frame.modality.eq("caption") & frame.research_split.ne("quarantine") & frame.sample_id.isin(captions)
    frame.loc[dependent,"research_split"]="quarantine"
    frame.loc[dependent,"exclusion_reason"]="caption_target_rgbd_quarantine"
    kept=product & frame.research_split.ne("quarantine")
    frame.loc[kept,"validation_status"]="rgbd_native_decode_shape_and_split_checked"
    train=kept & frame.research_split.eq("train")
    if frame.loc[train,"depth_pixel_sha256"].isin(held_depth).any():
        raise ValueError("Held depth copies remain in training")
    stats=dict(native_depth_files=len(depth),depth_errors=int(depth.depth_error.notna().sum()),
               missing_or_invalid_active=int(missing.sum()),shape_mismatches=int(dimensions.sum()),
               cross_held_depth_candidates=int(cross.sum()),
               group_peers_quarantined=int(peers.sum()),caption_derivatives_quarantined=int(dependent.sum()),
               product_roles=frame.loc[product,"research_split"].value_counts().to_dict(),
               spatial_registration="not implied by matching RGB/depth dimensions")
    pending=output/"manifest_rgbd_verified.tmp"
    frame.to_parquet(pending,index=False)
    pending.replace(output/"manifest_rgbd_verified.parquet")
    audit_pending = output / "rgbd_final_audit.tmp"
    audit_pending.write_text(json.dumps(stats, indent=2) + "\n")
    audit_pending.replace(output / "rgbd_final_audit.json")
    print(stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
