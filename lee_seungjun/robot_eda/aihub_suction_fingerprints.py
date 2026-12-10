"""Stream exact JPEG and decoded-pixel fingerprints, then isolate cross-split copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from PIL import Image

import _runtime_compat  # Add sibling packages for historical script invocations.
from data.zip_members import open_archive


def scan(root,output,workers):
    members=pd.read_parquet(output/"archive_members.parquet")
    rgb=members.loc[members.kind.eq(".jpg"),["archive_path","archive_member","member_id","modality","sample_name"]]
    chunks=list(rgb.groupby("archive_path",sort=False))
    storage=output/"fingerprints"
    storage.mkdir(exist_ok=True)

    def fingerprint(chunk):
        path,rows=chunk
        key=hashlib.sha256(path.encode()).hexdigest()[:20]
        target=storage/f"{key}.parquet"
        if target.exists():
            return target
        records=[]
        with open_archive(root/path) as archive:
            entries=archive.infolist()
            for row in rows.itertuples(index=False):
                record=row._asdict()
                try:
                    member=entries[row.member_id]
                    if member.filename!=row.archive_member:
                        raise ValueError("member mismatch")
                    body=archive.read(member)
                    with Image.open(io.BytesIO(body)) as source:
                        image=source.convert("RGB")
                        data=np.array(image)
                    record.update(sha256=hashlib.sha256(body).hexdigest(),
                                  pixel_sha256=hashlib.sha256(data).hexdigest(),
                                  width=image.width,height=image.height,error=None)
                except (OSError,BadZipFile,ValueError,RuntimeError) as err:
                    record.update(sha256=None,pixel_sha256=None,width=None,height=None,error=str(err))
                records.append(record)
        temp=target.with_suffix(".tmp")
        pd.DataFrame(records).to_parquet(temp,index=False)
        temp.replace(target)
        return target
    with ThreadPoolExecutor(workers) as pool:
        futures=[pool.submit(fingerprint,c) for c in chunks]
        parts=[]
        for i,future in enumerate(as_completed(futures),1):
            parts.append(future.result())
            if i%25==0:
                print(f"{i}/{len(futures)} archives scanned",flush=True)
    full=pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True)
    pending = output / "rgb_fingerprints.tmp"
    full.to_parquet(pending, index=False)
    pending.replace(output / "rgb_fingerprints.parquet")
    print(len(full),full.error.notna().sum(),flush=True)
    return full


def merge(output,full):
    path=output/"manifest_linked.parquet"
    frame=pd.read_parquet(path)
    full=full[["archive_path","archive_member","sha256","pixel_sha256","width","height","error"]].rename(
        columns={"archive_path":"rgb_archive_path","archive_member":"rgb_archive_member"})
    if full.duplicated(["rgb_archive_path","rgb_archive_member"]).any():
        raise ValueError("Nonunique archive locations")
    frame=frame.merge(full,on=["rgb_archive_path","rgb_archive_member"],how="left",validate="many_to_one")
    held=frame.research_split.isin(["val","test","holdout"])
    frozen=frame.modality.eq("robot") & frame.frozen_robot_split.isin(["val","test"])
    protect=held|frozen
    test_groups=set(frame.loc[protect,"group_id"].dropna())
    for column in ("sha256","pixel_sha256"):
        evaluation=set(frame.loc[protect,column].dropna())
        cross=frame[column].isin(evaluation) & frame.research_split.eq("train") & ~frame.modality.eq("robot")
        frame.loc[cross,"research_split"]="quarantine"
        frame.loc[cross,"exclusion_reason"]=f"held_{column}"
    cross_group=frame.group_id.isin(test_groups) & frame.research_split.eq("train") & ~frame.modality.eq("robot")
    frame.loc[cross_group,"research_split"]="quarantine"
    frame.loc[cross_group,"exclusion_reason"]="held_work_group"
    eligible=frame.research_split.ne("quarantine")
    bad=eligible & (frame.error.notna()|frame.sha256.isna()) & ~frame.modality.eq("robot")
    frame.loc[bad,"research_split"]="quarantine"
    frame.loc[bad,"exclusion_reason"]="missing_rgb_fingerprint"
    frame["validation_status"]=np.where(frame.sha256.notna(),"rgb_decoded_and_hashed","rgb_unverified")
    pending = output / "manifest_verified.tmp"
    frame.to_parquet(pending, index=False)
    pending.replace(output / "manifest_verified.parquet")
    frame.groupby(["modality","research_split","exclusion_reason"],dropna=False).size().rename("rows").reset_index().to_csv(
        output/"verified_split_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    table=args.output/"rgb_fingerprints.parquet"
    f=pd.read_parquet(table) if table.exists() else scan(args.root,args.output,args.workers)
    if (args.output/"manifest_linked.parquet").exists():
        merge(args.output,f)
