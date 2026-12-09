"""Matched preprocessing and synchronized end-to-end latency benchmark."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from aihub_integrated_inference import RobotInference
from aihub_phase6_baseline import save
from aihub_phase6_inference import Phase6Inference, SingleDecodeRobot
from aihub_phase6_shared import SharedRobot


def quantiles(samples):
    return dict(zip(("p50_ms","p95_ms","p99_ms"),np.quantile(samples,[.5,.95,.99])))


def run(results,weights,deploy,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension/full_data"
    ids=pd.read_parquet(source/"frames.parquet").query("role=='val'").frame_id.sample(32,random_state=42)
    paths=[source/"images/val"/f"{idx}.jpg" for idx in ids]
    rows=[]
    expected=None
    expected_prediction=None
    for name,cls in (("modular_original",RobotInference),("modular_single_decode",SingleDecodeRobot)):
        tick=perf_counter()
        net=cls(results,weights)
        load_seconds=perf_counter()-tick
        current=tuple(x.cpu().numpy() for x in net.prepare(paths[:8]))
        pred=net.infer(paths[:8])
        current_prediction=(pred[0],pred[1],*pred[2]["estimated"],pred[3])
        if expected is not None:
            if not all(np.array_equal(x,y) for x,y in zip(expected,current)):
                raise ValueError("Image preprocessing change failed exact parity")
            if not all(np.allclose(x,y,atol=1e-6) for x,y in zip(expected_prediction,current_prediction)):
                raise ValueError("Model prediction parity failed")
        expected,expected_prediction=current,current_prediction
        for count in (1,16):
            batch=paths[:count]
            for _ in range(6):
                net.infer(batch)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            samples=[]
            prep=[]
            for rep in range(48 if count==1 else 16):
                subset=paths[rep%len(paths):rep%len(paths)+1] if count==1 else paths[:count]
                start=perf_counter()
                net.infer(subset)
                torch.cuda.synchronize()
                samples.append((perf_counter()-start)*1000)
                start=perf_counter()
                net.prepare(subset)
                torch.cuda.synchronize()
                prep.append((perf_counter()-start)*1000)
            rows.append(dict(mode=name,batch=count,repeats=len(samples),images_s=1000*count/np.mean(samples),
                             preprocessing_p50_ms=np.median(prep),load_seconds=load_seconds,
                             allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,**quantiles(samples)))
        del net
        torch.cuda.empty_cache()
    tick=perf_counter()
    enhanced=Phase6Inference(deploy)
    loaded=perf_counter()-tick
    for path in paths[:6]:
        enhanced.predict(path)
    torch.cuda.reset_peak_memory_stats()
    samples=[enhanced.predict(paths[i%len(paths)])["latency_ms"] for i in range(40)]
    rows.append(dict(mode="phase6_full_api",batch=1,repeats=len(samples),images_s=1000/np.mean(samples),
                     load_seconds=loaded,allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                     **quantiles(samples)))
    cnn=SharedRobot(weights,6).cuda().eval()
    checkpoint=results/"phase6/shared/kd_dropout_42.pt"
    cnn.load_state_dict(torch.load(checkpoint,weights_only=True)["model"])
    joints=torch.zeros((1,6),device="cuda")
    available=torch.zeros((1,6),device="cuda",dtype=torch.bool)
    visual_front=enhanced.model
    for _ in range(6):
        with torch.inference_mode(),torch.autocast("cuda",torch.float16):
            _,im,mask,box,found,_=visual_front.observations(paths[:1])
            cnn(im,mask,box,found,joints,available)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings=[]
    for i in range(40):
        start=perf_counter()
        with torch.inference_mode(),torch.autocast("cuda",torch.float16):
            _,im,mask,box,found,_=visual_front.observations(paths[i%len(paths):i%len(paths)+1])
            cnn(im,mask,box,found,joints,available)
        torch.cuda.synchronize()
        timings.append((perf_counter()-start)*1000)
    rows.append(dict(mode="shared_kd_core",batch=1,repeats=len(timings),images_s=1000/np.mean(timings),
                     allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,**quantiles(timings)))
    save(rows,output,"benchmark")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("results","weights","deploy","output"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
