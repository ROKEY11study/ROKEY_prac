"""Compare the same RGB-D samples across ZIP, selected extraction and resize cache."""
import argparse
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aihub_suction_data import ProductRGBDDataset


class Staged(ProductRGBDDataset):
    def __init__(self,*args,cache,**kwargs):
        super().__init__(*args,**kwargs)
        self.cache=cache

    def member(self,row,key):
        return (self.cache/f"{row.name:05d}.{key}").read_bytes()


class Resized(ProductRGBDDataset):
    def __init__(self,*args,cache,**kwargs):
        super().__init__(*args,**kwargs)
        self.cache=cache

    def __getitem__(self,index):
        with np.load(self.cache/f"{index:05d}.npz",allow_pickle=False) as record:
            return dict(zip(("rgb","depth"),(record["rgb"],record["depth"])))


def timed(dataset,workers,expect):
    options=dict(batch_size=32,num_workers=workers)
    if workers:
        options.update(persistent_workers=True,prefetch_factor=2)
    a=DataLoader(dataset,**options)
    times=[]
    for _ in range(2):
        tick=perf_counter()
        rows=sum(len(batch["rgb"]) for batch in a)
        if rows!=expect:
            raise ValueError("Benchmark sample count changed")
        times.append(perf_counter()-tick)
    return times


def run(data,out):
    if shutil.disk_usage(out).free < 51*2**30:
        raise RuntimeError("At least 51 GiB free required before bounded staging")
    base=out/"io_benchmark_cache"
    base.mkdir(exist_ok=True)
    rows=pd.read_parquet(out/"manifest_linked.parquet")
    rows=rows.loc[rows.modality.eq("product")&rows.research_split.eq("train")]
    # Archive-aware ordering is applied identically to all loader implementations.
    rows=rows.sample(n=192,random_state=42).sort_values(["rgb_archive_path","rgb_member_id"])
    zip_reader=ProductRGBDDataset(data,rows,"train",size=128)
    start=perf_counter()
    for index,row in zip_reader.rows.iterrows():
        for key in ("rgb","depth"):
            file=base/f"{index:05d}.{key}"
            if not file.exists():
                file.write_bytes(zip_reader.member(row,key))
    extract_seconds=perf_counter()-start
    staged=Staged(data,rows,"train",size=128,cache=base)
    start=perf_counter()
    for index in range(len(staged)):
        target=base/f"{index:05d}.npz"
        if not target.exists():
            sample=staged[index]
            np.savez(target,rgb=sample["rgb"],depth=sample["depth"])
    resize_seconds=perf_counter()-start
    cached=Resized(data,rows,"train",size=128,cache=base)
    for index in range(len(staged)):
        expected=zip_reader[index]
        for src in (staged[index],cached[index]):
            for key in ("rgb","depth"):
                if not np.array_equal(expected[key],src[key]) or expected[key].dtype!=src[key].dtype:
                    raise ValueError(f"Image parity failed for {index}, {key}")
    zip_reader.store.close()
    raw_size=sum(p.stat().st_size for p in base.iterdir() if p.suffix in (".rgb",".depth"))
    resized_size=sum(p.stat().st_size for p in base.glob("*.npz"))
    records=[]
    for name,dataset,bytes_,prep in (("zip",zip_reader,0,0.),("selected_extraction",staged,raw_size,extract_seconds),
                                    ("resize_cache",cached,resized_size,resize_seconds)):
        for workers in (0,4):
            cold,warm=timed(dataset,workers,len(dataset))
            records.append(dict(mode=name,workers=workers,rows=len(dataset),preparation_seconds=prep,
                                persistent_second_epoch_seconds=warm,first_epoch_seconds=cold,
                                first_epoch_samples_s=len(dataset)/cold,
                                second_epoch_samples_s=len(dataset)/warm,additional_bytes=bytes_,
                                exact_rgbd_parity=True))
    table=pd.DataFrame(records)
    table.to_csv(out/"io_benchmark_comparison.csv",index=False)
    table.to_parquet(out/"io_benchmark_comparison.parquet",index=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
