"""Load verified product and frozen robot checkpoints for an offline report."""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from aihub_phase6_inference import Phase6Inference
from aihub_suction_affordance import UNetLite
from aihub_suction_data import GraspPoseDataset
from aihub_suction_pointnet import estimate_axis, load_axis_ensemble
from aihub_suction_mask_fusion import EarlyHead, load_mask_checkpoint
from aihub_suction_preview import load_product_checkpoints, preview_product


class OfflineObservations:
    def __init__(self, manifest):
        self.root = manifest.parent
        self.config = json.loads(manifest.read_text())
        self.product_models = load_product_checkpoints(
            *(self.root / self.config[key] for key in ("product_segmentation", "point_heatmap", "depth_preprocessing"))
        )
        self.mask_candidate = None
        if "mask_conditioned_point" in self.config:
            point_detector_path = self.root / self.config["point_mask_segmentation"]
            same_detector = point_detector_path.resolve() == (self.root / self.config["product_segmentation"]).resolve()
            detector = self.product_models[0] if same_detector else YOLO(point_detector_path)
            weights = load_mask_checkpoint(self.root / self.config["mask_conditioned_point"])
            point_head = EarlyHead(use_mask=True).cuda().eval()
            point_head.load_state_dict(weights["model"])
            self.mask_candidate = detector, point_head, float(weights["depth_scale"])
        self.axis_models = load_axis_ensemble(self.root / path for path in self.config.get("pointnet_axis_models", []))
        self.region_model = None
        if "suction_region_model" in self.config:
            weights = torch.load(self.root / self.config["suction_region_model"], map_location="cpu", weights_only=True)
            region = UNetLite(5).cuda().eval()
            region.load_state_dict(weights["model"])
            self.region_model = region, float(weights["depth_raw_p95"])
        self.robot = None

    def predict(self, rgb, depth, intrinsics, *, sample_id=None, robot_image=None, joints=None):
        result = preview_product(rgb, depth, intrinsics, self.product_models, sample_id=sample_id,
                                 mask_candidate=self.mask_candidate, region_model=self.region_model)
        pixel = result["pixel_candidate"]
        result["learned_axis"] = estimate_axis(depth, intrinsics, pixel, self.axis_models) if pixel is not None and self.axis_models else None
        robot = None
        if robot_image is not None:
            if not robot_image.is_file():
                raise FileNotFoundError(f"Expected a robot image file: {robot_image}")
            if self.robot is None:
                self.robot = Phase6Inference(self.root / self.config["robot_manifest"])
            robot = self.robot.predict(robot_image, joints)
        return {
            "product_observation": result,
            "robot_observation": robot,
            "cross_sensor_registration": "unverified",
            "product_used_in_robot_forecast": False,
        }


def run(manifest, data, split, index, robot_image, joints):
    model = OfflineObservations(manifest)
    dataset = GraspPoseDataset(data, manifest.parent / model.config["product_dataset"], split)
    try:
        sample = dataset[index]
        return model.predict(sample["rgb"], sample["depth"],
                             sample["label"]["camera_info"]["camera_intrinsic_param"],
                             sample_id=sample["sample_id"], robot_image=robot_image, joints=joints)
    finally:
        dataset.store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--split", default="val")
    parser.add_argument("--index", type=int, default=8)
    parser.add_argument("--robot-image", type=Path)
    parser.add_argument("--joints", type=float, nargs=6)
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, indent=2, allow_nan=False))
