"""Measure the performance and inference cost of each verified segmentation checkpoint."""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from ultralytics import YOLO


def run(output):
    paths = output / "yolo_verified_holdout"
    validation = pd.read_csv(paths / "validation_by_scale.csv")
    scale = output / "yolo_verified_scale"
    sources = (scale / "train_005pct/val.txt").read_text().splitlines()
    rng = np.random.default_rng(42)
    chosen = rng.choice(sources, 30, replace=False)
    inputs = []
    for name in chosen:
        with Image.open(name) as image:
            inputs.append(np.asarray(image.convert("RGB"))[:,:,::-1].copy())
    rows = []
    for row in validation.itertuples(index=False):
        model = YOLO(Path(row.checkpoint))
        options = dict(imgsz=512, conf=.25, max_det=20, device=0, verbose=False)
        for rgb in inputs[:6]:
            model.predict(rgb, **options)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        latency = []
        for _ in range(3):
            for rgb in inputs[6:]:
                begin = perf_counter()
                model.predict(rgb, **options)
                torch.cuda.synchronize()
                latency.append((perf_counter()-begin)*1000)
        p50,p95,p99=np.quantile(latency,[.5,.95,.99])
        history = pd.read_csv(scale / f"train_{row.size_pct:03}pct/fit/results.csv")
        rows.append(dict(size_pct=row.size_pct, train_groups=row.train_groups, observations=len(latency),
                         p50_ms=p50, p95_ms=p95, p99_ms=p99,
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                         train_seconds=history["time"].iloc[-1]))
        del model
        torch.cuda.empty_cache()
    comparison = validation.merge(pd.DataFrame(rows), on=["size_pct","train_groups"],validate="one_to_one")
    objectives = comparison[["metrics/mAP50-95(M)", "p50_ms", "peak_allocated_mib"]].to_numpy() * [-1,1,1]
    comparison["observed_nondominated"] = [
        not ((objectives <= row).all(axis=1) & (objectives < row).any(axis=1)).any()
        for row in objectives
    ]
    comparison.to_csv(output / "segmentation_pareto.csv",index=False)
    comparison.to_parquet(output / "segmentation_pareto.parquet",index=False)
    figure, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    values = comparison["metrics/mAP50-95(M)"]
    for axis, field, title in zip(axes, ("train_seconds","p50_ms"), ("Training time (s)", "Warmed batch-1 p50 (ms)")):
        axis.scatter(comparison[field],values,c=comparison.observed_nondominated.map({True:"#1d526b",False:"#81888d"}))
        for x,y,p in zip(comparison[field],values,comparison.size_pct):
            axis.annotate(f"{p}%",(x,y),xytext=(3,5),textcoords="offset points")
        axis.set(xlabel=title,ylabel="Validation Mask mAP50–95")
        axis.grid(alpha=.2)
    figure.savefig(output/"figures/segmentation_pareto.png",dpi=160)
    plt.close(figure)
    print(comparison[["size_pct","train_seconds","p50_ms","p95_ms","peak_allocated_mib",
                      "metrics/mAP50-95(M)","observed_nondominated"]].to_string(index=False),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
