"""Resume a native-bit-depth PNG audit with one output shard per source ZIP."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
import pandas as pd

import _runtime_compat  # Add sibling packages for historical script invocations.
from data.zip_members import open_archive


def run(root, output, workers):
    cv2.setNumThreads(1)
    members = pd.read_parquet(output / "archive_members.parquet",
                              columns=["kind", "archive_path", "archive_member", "member_id"])
    png = members.loc[members.kind.eq(".png")]
    shards = output / "depth_audit_shards"
    shards.mkdir(exist_ok=True)

    def scan(item):
        name, rows = item
        key = hashlib.sha256(name.encode()).hexdigest()[:20]
        target = shards / f"{key}.parquet"
        if target.exists():
            return target
        records = []
        with open_archive(root / name) as archive:
            entries = archive.infolist()
            for row in rows.itertuples(index=False):
                result = dict(archive_path=name, archive_member=row.archive_member, member_id=row.member_id,
                              width=None,height=None,valid_fraction=None,median_raw=None,png_sha256=None,
                              depth_pixel_sha256=None,error=None)
                try:
                    entry = entries[row.member_id]
                    if entry.filename != row.archive_member:
                        raise ValueError("member mismatch")
                    payload = archive.read(entry)
                    depth = cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
                    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
                        raise ValueError("expected a native single-channel uint16 depth image")
                    height,width = depth.shape
                    good = depth != 0
                    # Sample a fixed one-in-64 grid for the raw-code median only.
                    grid = depth[::8,::8]
                    valid_grid = grid[grid != 0]
                    result.update(width=width,height=height,valid_fraction=good.mean(),
                                  median_raw=float(np.median(valid_grid)) if len(valid_grid) else None,
                                  png_sha256=hashlib.sha256(payload).hexdigest(),
                                  depth_pixel_sha256=hashlib.sha256(depth.astype("<u2",copy=False)).hexdigest())
                    if not good.any():
                        result["error"]="all_zero_depth"
                except (OSError,BadZipFile,ValueError,RuntimeError,cv2.error) as err:
                    result["error"]=f"{type(err).__name__}: {err}"
                records.append(result)
        tmp=target.with_suffix(".tmp")
        pd.DataFrame(records).to_parquet(tmp,index=False)
        tmp.replace(target)
        return target

    groups=list(png.groupby("archive_path",sort=False))
    with ThreadPoolExecutor(workers) as pool:
        pending=[pool.submit(scan,g) for g in groups]
        paths=[]
        for number,future in enumerate(as_completed(pending),1):
            paths.append(future.result())
            if number%25==0:
                print(f"{number}/{len(groups)} depth archives checked",flush=True)
    table=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    ids=["archive_path","member_id"]
    expected=pd.MultiIndex.from_frame(png[ids])
    actual=pd.MultiIndex.from_frame(table[ids])
    if len(expected)!=len(actual) or not actual.is_unique or not expected.isin(actual).all():
        raise ValueError("Depth scan coverage differs from the ZIP index")
    pending=output/"depth_audit.tmp"
    table.to_parquet(pending,index=False)
    pending.replace(output/"depth_audit.parquet")
    print(dict(total=len(table),errors=int(table.error.notna().sum())),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=2)
    run(**vars(p.parse_args()))
