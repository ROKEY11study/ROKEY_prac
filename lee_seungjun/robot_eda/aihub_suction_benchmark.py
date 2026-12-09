"""Measure warmed single-observation latency and allocated GPU memory."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from aihub_suction_data import GraspPoseDataset
from aihub_suction_offline_inference import OfflineObservations


def benchmark(root, output, robot_image):
    config = json.loads((output / "offline_observation_manifest.json").read_text())
    selection = json.loads((output / "yolo_verified_holdout/selection.json").read_text())
    config["product_segmentation"] = selection["checkpoint"]
    config["suction_region_model"] = "affordance_verified/affordance_rgbd.pt"
    config["product_selection"] = dict(size_pct=selection["size_pct"], criterion=selection["criterion"])
    manifest = output / "offline_selected_manifest.json"
    manifest.write_text(json.dumps(config, indent=2)+"\n")

    started = perf_counter()
    runner = OfflineObservations(manifest)
    load_seconds = perf_counter() - started
    dataset = GraspPoseDataset(root, output / config["product_dataset"], "val")
    indices = dataset.rows.sample(n=30, random_state=92).index
    samples = []
    decode_times = []
    for index in indices:
        started = perf_counter()
        sample = dataset[index]
        intrinsics = sample["label"]["camera_info"]["camera_intrinsic_param"]
        samples.append((sample["sample_id"], sample["rgb"], sample["depth"], intrinsics))
        decode_times.append((perf_counter() - started) * 1000)
    dataset.store.close()

    paths = [("product_rgbd", None), ("product_and_robot_camera", robot_image)]
    rows = []
    for mode, robot in paths:
        if mode == "product_and_robot_camera" and robot is None:
            continue
        for sample in samples[:6]:
            runner.predict(*sample[1:], sample_id=sample[0], robot_image=robot)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        latency = []
        for _ in range(3):
            for sample_id, rgb, depth, intrinsics in samples[6:]:
                torch.cuda.synchronize()
                start = perf_counter()
                result = runner.predict(rgb, depth, intrinsics, sample_id=sample_id, robot_image=robot)
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1000
                latency.append(elapsed)
                rows.append(dict(mode=mode, sample_id=sample_id, elapsed_ms=elapsed,
                                 product_ms=result["product_observation"]["elapsed_ms"],
                                 robot_ms=result["robot_observation"]["latency_ms"] if robot else None))
        for row in rows:
            if row["mode"] == mode:
                row["peak_gpu_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                row["peak_gpu_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20

    all_times = pd.DataFrame(rows)
    all_times.to_parquet(output / "selected_inference_latency_samples.parquet", index=False)
    measurements = []
    for mode, group in all_times.groupby("mode"):
        p50, p95, p99 = np.quantile(group.elapsed_ms, [.5, .95, .99])
        measurements.append(dict(mode=mode, gpu=torch.cuda.get_device_name(), batch=1, observations=len(group), p50_ms=p50,
                                 p95_ms=p95, p99_ms=p99,
                                 peak_gpu_allocated_mib=group.peak_gpu_allocated_mib.max(),
                                 peak_gpu_reserved_mib=group.peak_gpu_reserved_mib.max(),
                                 zip_rgbd_decode_p50_ms=np.median(decode_times),
                                 product_constructor_seconds=load_seconds))
    summary = pd.DataFrame(measurements)
    summary.to_csv(output / "selected_inference_benchmark.csv", index=False)
    summary.to_parquet(output / "selected_inference_benchmark.parquet", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--robot-image", type=Path)
    benchmark(**vars(parser.parse_args()))
