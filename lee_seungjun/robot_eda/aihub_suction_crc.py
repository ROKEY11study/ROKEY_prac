"""Resumable validation of archival CRCs without extraction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile, ZipFile

import pandas as pd


def run(root,output,workers):
    ledger=output/"zip_crc.jsonl"
    current={}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            entry=json.loads(line)
            current[entry["archive_path"]]=entry
    queue=[]
    for path in sorted(root.rglob("*.zip")):
        key=str(path.relative_to(root))
        info=path.stat()
        if current.get(key,{}).get("stamp") != [info.st_size,info.st_mtime_ns]:
            queue.append((path,key,[info.st_size,info.st_mtime_ns]))
    def verify(triple):
        path,key,stamp=triple
        start=monotonic()
        try:
            with ZipFile(path,metadata_encoding="cp866") as z:
                bad=z.testzip()
            error=None if bad is None else f"CRC mismatch: {bad}"
        except (OSError,BadZipFile,RuntimeError,NotImplementedError) as e:
            error=f"{type(e).__name__}: {e}"
        return dict(archive_path=key,stamp=stamp,crc_ok=error is None,error=error,seconds=monotonic()-start)
    with ledger.open("a") as log, ThreadPoolExecutor(workers) as pool:
        for entry in pool.map(verify,queue):
            current[entry["archive_path"]]=entry
            log.write(json.dumps(entry,ensure_ascii=False)+"\n")
            log.flush()
    table=pd.DataFrame(current.values())
    table.to_parquet(output/"zip_crc.parquet",index=False)
    print(table.crc_ok.value_counts().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    run(**vars(p.parse_args()))
