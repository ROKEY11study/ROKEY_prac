"""Confirm caption links by image bytes or decoded pixels, and enforce held splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aihub_suction_data import ZipMembers
from aihub_suction_manifest import logical


def read(store,row):
    return store.read(row.rgb_archive_path,row.rgb_member_id,row.rgb_archive_member)


def exact_pixels(a,b):
    with Image.open(io.BytesIO(a)) as first, Image.open(io.BytesIO(b)) as second:
        return first.size==second.size and np.array_equal(
            np.asarray(first.convert("RGB")),np.asarray(second.convert("RGB")))


def run(root,output,workers):
    path=output/"manifest.parquet"
    frame=pd.read_parquet(path)
    base=frame.loc[frame.modality.ne("caption") & frame.rgb_archive_path.notna()]
    by_name=base.groupby("sample_name").indices
    by_digest=base.groupby(["rgb_crc32","rgb_bytes"]).indices
    captions=frame.loc[frame.modality.eq("caption") & frame.matching_status.eq("complete")].sort_values(
        "rgb_member_id")
    cols=["sample_name","image_id","rgb_archive_path","rgb_member_id","rgb_archive_member","rgb_crc32",
          "rgb_bytes","sample_id","research_split","group_id","modality"]
    base=list(base[cols].itertuples(index=False))

    def compare(chunk):
        store=ZipMembers(root)
        result=[]
        try:
            for caption in chunk[cols].itertuples(index=False):
                candidates=set(by_name.get(caption.sample_name,()))
                if isinstance(caption.image_id,str):
                    candidates.update(by_name.get(logical(caption.image_id),()))
                candidates.update(by_digest.get((caption.rgb_crc32,caption.rgb_bytes),()))
                matched=[]
                status="no_index_candidate"
                if candidates:
                    try:
                        blob=read(store,caption)
                        digest=hashlib.sha256(blob).digest()
                        status="different_bytes_and_pixels"
                        for i in sorted(candidates):
                            target=base[i]
                            other=read(store,target)
                            if hashlib.sha256(other).digest()==digest:
                                matched.append((target,"sha256"))
                            elif exact_pixels(blob,other):
                                matched.append((target,"pixels"))
                    except (ValueError,OSError) as e:
                        status=f"read_error:{type(e).__name__}"
                ids=[target.sample_id for target,_ in matched]
                roles={target.research_split for target,_ in matched}
                if matched and len(roles)==1 and "quarantine" not in roles:
                    role=next(iter(roles))
                    status="sha256" if any(method=="sha256" for _,method in matched) else "pixels"
                else:
                    role="quarantine"
                    if matched:
                        status="conflicting_or_quarantined_image"
                result.append(dict(sample_id=caption.sample_id,caption_link=status,research_split=role,
                                   linked_sample_ids=ids))
        finally:
            store.close()
        return result
    chunks=[captions.iloc[i:i+256] for i in range(0,len(captions),256)]
    with ThreadPoolExecutor(workers) as pool:
        links=pd.DataFrame(r for chunk in pool.map(compare,chunks) for r in chunk)
    links.to_parquet(output/"caption_links.parquet",index=False)
    indexed=links.set_index("sample_id")
    frame["caption_link"]=frame.sample_id.map(indexed.caption_link)
    update=frame.sample_id.isin(indexed.index)
    verified=frame.sample_id.map(indexed.research_split)
    # A verified image link still cannot introduce a caption into a contradictory filename group.
    held=set(frame.loc[frame.research_split.isin(["holdout","val","test"]),"group_id"].dropna())
    conflicts=verified.eq("train") & frame.group_id.isin(held)
    verified=verified.mask(conflicts,"quarantine")
    frame.loc[update,"research_split"]=verified[update]
    failed=update & verified.eq("quarantine")
    frame.loc[update,"exclusion_reason"]=""
    frame.loc[failed,"exclusion_reason"]=frame.loc[failed,"caption_link"]
    frame.loc[conflicts,"exclusion_reason"]="held_filename_group_conflict"
    frame.to_parquet(output/"manifest_linked.parquet",index=False)
    frame.groupby(["modality","research_split","exclusion_reason"],dropna=False).size().rename("rows").reset_index().to_csv(
        output/"linked_split_summary.csv",index=False)
    print(links.caption_link.value_counts().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    run(**vars(p.parse_args()))
