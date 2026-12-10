"""Compare frozen product detections with raw proposals on recorded Gazebo and AI Hub frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aihub_suction_data import GraspPoseDataset
from runtime.inference.product import Observations


@torch.inference_mode()
def inspect(model, rgb, depth, intrinsics):
    frozen = model.predict(rgb, depth, intrinsics)["product_observation"]
    product = model.product
    categories = product.classification
    detector = product.detector(categories["checkpoint"][0])
    frame = rgb[:, :, ::-1].copy()
    by_size = {}
    for size in (512, 640, 768):
        proposals = detector.predict(
            frame, imgsz=size, device=0, conf=.001, max_det=100, quantize=16,
            iou=categories.get("nms", .7), verbose=False,
        )[0].boxes
        by_size[size] = proposals.conf.cpu().tolist()
    scores = by_size[512]
    return dict(rgb_shape=list(rgb.shape), depth_shape=list(depth.shape), depth_dtype=str(depth.dtype),
                rgb_dtype=str(rgb.dtype), valid_depth=int(np.count_nonzero(depth)), classes=len(detector.names),
                distinct_class_names=len(set(detector.names.values())),
                reference_confidence=categories["confidence"], raw_proposals=len(scores),
                highest_proposal=max(scores) if scores else None,
                highest_by_input_size={str(size): max(values) if values else None
                                       for size, values in by_size.items()},
                proposals_above={str(cut): sum(score >= cut for score in scores)
                                 for cut in (.01, .05, .10, .25, categories["confidence"])},
                frozen_detections=len(frozen["product_categories"]),
                segmentation_instances=len(frozen["instance_polygons"]),
                heatmap_candidates=len(frozen["candidates"]),
                learned_axis=frozen["learned_axis"] is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("gazebo", type=Path, nargs="+", help="NPZ files with RGB, mm depth and fx,fy,cx,cy")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-index", type=int, nargs="+", default=[9])
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = Observations(args.manifest)
    report = {"gazebo": [], "aihub_validation": []}
    for path in args.gazebo:
        with np.load(path, allow_pickle=False) as frame:
            intrinsics = dict(zip(("fx", "fy", "cx", "cy"), frame["intrinsics"]))
            report["gazebo"].append(dict(fixture=path.name, **inspect(model, frame["rgb"], frame["depth"], intrinsics)))
    data = GraspPoseDataset(args.data_root, model.config["product_dataset"], "val")
    try:
        for index in args.validation_index:
            row = data[index]
            report["aihub_validation"].append(dict(
                manifest_index=index, **inspect(model, row["rgb"], row["depth"],
                                               row["label"]["camera_info"]["camera_intrinsic_param"])))
    finally:
        data.store.close()
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
