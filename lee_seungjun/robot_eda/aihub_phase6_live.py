"""Run the deployed modular checkpoint path on every Validation frame."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from aihub_integrated_inference import RobotInference
from aihub_phase6_baseline import metrics, save
from aihub_state_pairs import JOINTS


def run(results,weights,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension"
    frame=pd.read_parquet(source/"full_data/frames.parquet").query("role=='val'").reset_index(drop=True)
    pairs=pd.read_parquet(source/"pairs/pairs.parquet").query("role=='val'")
    root=source/"full_data/images/val"
    ids=frame.frame_id.to_numpy(str)
    labels=frame[JOINTS].to_numpy(np.float32)
    system=RobotInference(results,weights)
    size=32
    data=[]
    for offset in range(0,len(frame),size):
        key=output/f"batch_{offset:06d}.npz"
        current=ids[offset:offset+size]
        if key.exists():
            with np.load(key) as z:
                if not np.array_equal(z["frame_id"],current):
                    raise ValueError("Live cache ordering mismatch")
                data.append(dict(z))
            continue
        paths=[root/f"{idx}.jpg" for idx in current]
        pose,rgb,out,found=system.infer(paths,labels[offset:offset+size])
        chunk=dict(frame_id=current,pose=pose,rgb=rgb,found=found)
        for mode,(score,delta) in out.items():
            chunk[mode]=score
            chunk[f"delta_{mode}"]=delta
        pending=key.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.savez_compressed(stream,**chunk)
        pending.replace(key)
        data.append(chunk)
        if offset%1024==0:
            print("live may include completed frames",offset,flush=True)
    combined={k:np.concatenate([d[k] for d in data]) for k in data[0]}
    np.savez_compressed(output/"predictions.npz",**combined)
    y=np.array([system.classes.index(t) for t in frame.behavior])
    rare=system.classes.index("상품 이송 실패")
    indices=pd.Index(ids).get_indexer(pairs.frame_id_t)
    target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy()
    records=[]
    for mode in ("measured","estimated","rgb"):
        values=metrics(combined[mode],y,rare,frame.video_id.to_numpy())
        error=None if mode=="rgb" else np.sqrt(np.square(combined[f"delta_{mode}"][indices]-target).mean())
        records.append(dict(mode=mode,rows=len(frame),pair_rows=len(pairs),pose_mae=np.abs(combined["pose"]-labels).mean(),
                            j6_mae=np.abs(combined["pose"][:,-1]-labels[:,-1]).mean(),
                            roi_found=combined["found"].mean(),delta_rmse=error,**values))
    save(records,output,"live")
    sample=root/f"{ids[0]}.jpg"
    for _ in range(10):
        system.infer([sample])
    torch.cuda.synchronize()
    timings=[]
    for _ in range(50):
        tick=perf_counter()
        system.infer([sample])
        torch.cuda.synchronize()
        timings.append(1000*(perf_counter()-tick))
    p50,p95,p99=np.quantile(timings,[.5,.95,.99])
    save([dict(mode="modular_batch1",runs=len(timings),p50_ms=p50,p95_ms=p95,p99_ms=p99,
               process_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)],output,"latency")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("results","weights","output"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
