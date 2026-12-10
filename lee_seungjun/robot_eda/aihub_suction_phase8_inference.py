"""Phase-eight offline inference with explicit product and robot observation paths."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from ultralytics import YOLO

from aihub_phase6_inference import Phase6Inference
from aihub_suction_affordance import UNetLite
from aihub_suction_data import GraspPoseDataset
from aihub_suction_mask_fusion import EarlyHead
from aihub_suction_phase8_axis import one_model
from aihub_suction_phase8_grasp import ROIHeatmap, batch, point_output, points, warp
from aihub_suction_phase8_product_selection import roi_predictions
from aihub_suction_phase8_roi import build
from aihub_suction_pointnet import SurfacePointNet, encode_cloud, load_axis_ensemble
from aihub_suction_preview import backproject_depth_code, encode_region
from aihub_suction_surface import neighbor_points, neighborhood


def predict_axis(depth, intr, pixel, networks, radii, samples=160):
    axes = []
    for radius in radii:
        support = neighbor_points(depth, intr, *pixel, radius=radius)
        encoded = encode_cloud(support[0]) if support is not None else None
        if encoded is not None:
            cloud, valid = encoded
            for net in networks:
                axes.append(one_model(net, cloud[None, :samples], valid[None, :samples]).cpu().numpy()[0])
    if not axes:
        return None
    axes = np.stack(axes)
    eigenvalues, basis = np.linalg.eigh((axes.T @ axes)/len(axes))
    direction = basis[:, -1]
    direction *= np.sign(direction[np.abs(direction).argmax()])
    return dict(axis_camera=direction.tolist(), sign_is_arbitrary=True, ensemble_agreement=float(eigenvalues[-1]),
                radii_px=list(radii))


class Phase8Product:
    def __init__(self, config, *, classification=True):
        self.config = config
        self.detectors = {}
        for key in ("display_segmentation", "point_segmentation"):
            self.detector(config[key])
        state = torch.load(config["point_checkpoint"], map_location="cpu", weights_only=True)
        self.kind, self.size, self.depth_scale = state["kind"], state["size"], state["depth_scale"]
        self.point = (ROIHeatmap() if self.kind == "roi" else EarlyHead(True)).cuda().eval()
        self.point.load_state_dict(state["model"])
        state = torch.load(config["region_checkpoint"], map_location="cpu", weights_only=True)
        self.region = UNetLite(5).cuda().eval()
        self.region.load_state_dict(state["model"])
        self.region_scale = float(state["depth_raw_p95"])
        if config.get("axis_checkpoint"):
            axis = SurfacePointNet(False).eval()
            weights = torch.load(config["axis_checkpoint"], map_location="cpu", weights_only=True)
            axis.load_state_dict(weights["model"])
            self.axis_models = [axis]
            self.radii = weights["radii"]
            self.axis_samples = weights.get("samples", 160)
        else:
            self.axis_models = load_axis_ensemble(config["phase7_axis"])
            self.radii = [23]
            self.axis_samples = 160
        self.classification = config.get("product_categories") if classification else None
        self.roi = None
        if self.classification:
            paths = self.classification["checkpoint"]
            self.detector(paths[0])
            if self.classification["method"] == "localization_roi":
                state = torch.load(paths[1], map_location="cpu", weights_only=True)
                self.names = state["names"]
                self.roi = build(self.names).eval()
                self.roi.load_state_dict(state["model"])
            else:
                self.names = self.detector(paths[0]).names

    def detector(self, path):
        if path not in self.detectors:
            self.detectors[path] = YOLO(path)
        return self.detectors[path]

    @torch.inference_mode()
    def predict(self, rgb, depth, intrinsics):
        start = perf_counter()
        frame = rgb[:, :, ::-1].copy()
        predicted = {}
        for kind in ("display_segmentation", "point_segmentation"):
            path = self.config[kind]
            if path not in predicted:
                predicted[path] = self.detector(path).predict(frame, imgsz=512, device=0, conf=.25, max_det=50,
                                                               retina_masks=True, verbose=False)[0]
        display = predicted[self.config["display_segmentation"]]
        support = predicted[self.config["point_segmentation"]]
        side = 192
        if support.masks is None:
            mask = np.zeros((1, side, side), dtype=bool)
        else:
            image = support.masks.data.amax(0)[None, None].float()
            mask = F.interpolate(image, size=(side, side), mode="nearest")[:, 0].cpu().numpy() > 0
        sample = {
            "rgb": np.array(Image.fromarray(rgb).resize((side, side), Image.Resampling.BILINEAR))[None],
            "depth": np.array(Image.fromarray(depth).resize((side, side), Image.Resampling.NEAREST))[None],
        }
        point_config = self.config.get("point_operating", {})
        transform = warp(mask, point_config.get("padding", .10)) if self.kind == "roi" else None
        with torch.autocast("cuda", dtype=torch.float16):
            sample_input = batch(sample, mask, [0], self.depth_scale, self.size, transform)
            heatmap = point_output(self.point, sample_input, self.kind)
            heat_scale = point_config.get("heat_scale", 1.)
            if heat_scale != 1.:
                size = round(heatmap.shape[-1] * heat_scale)
                heatmap = F.interpolate(heatmap[:, None], size=(size, size), mode="bilinear",
                                        align_corners=False)[:, 0]
            uv = points(heatmap, sample_input[2], point_config.get("top_k", 5),
                        transform.cuda() if transform is not None else None,
                        threshold=point_config.get("peak", 0.),
                        separation=point_config.get("separation", 1))[0]
            area_rgb, area_z, area_mask = batch(sample, mask, [0], self.region_scale, 128)
            logits = self.region(torch.cat((area_rgb, area_z), dim=1))
            threshold = self.config.get("region_operating", {}).get("threshold", .50)
            threshold_logit = float(np.log(threshold / (1-threshold)))
            region = logits.ge(threshold_logit) & area_mask[:, 0].gt(0)
        h, w = depth.shape
        candidates = []
        for guess in uv[np.isfinite(uv).all(1)]:
            px = np.clip(guess*[w,h], [0,0], [w-1,h-1]).astype(int).tolist()
            candidates.append(dict(uv=px, camera_depth_code_xyz=backproject_depth_code(depth, px, intrinsics)))
        first = candidates[0]["uv"] if candidates else None
        plane = neighborhood(depth, intrinsics, *first, 23) if first else None
        axis = predict_axis(depth, intrinsics, first, self.axis_models, self.radii, self.axis_samples) if first else None
        class_boxes = []
        if self.classification:
            checkpoint = self.classification["checkpoint"][0]
            proposal = self.detector(checkpoint).predict(frame, imgsz=512, device=0, conf=.001, max_det=100,
                                                         iou=self.classification.get("nms", .7),
                                                         quantize=16, verbose=False)[0]
            confidence = proposal.boxes.conf.cpu().numpy()
            bbox = proposal.boxes.xyxy.cpu().numpy()
            if self.roi is not None:
                ids, confidence = roi_predictions(self.roi, Image.fromarray(rgb), bbox, confidence)
            else:
                ids = proposal.boxes.cls.cpu().numpy().astype(int)
            cutoff = self.classification["confidence"]
            class_boxes = [dict(product=self.names[idx], bbox=bounds.tolist(), score=float(score))
                           for idx, bounds, score in zip(ids, bbox, confidence) if score >= cutoff]
        masks = [coordinates.tolist() for coordinates in display.masks.xy] if display.masks is not None else []
        return dict(instance_polygons=masks, detection_boxes=display.boxes.xyxy.cpu().tolist(),
                    product_categories=class_boxes, suction_region=encode_region(region.cpu().numpy()[0]),
                    candidates=candidates, pixel_candidate=first,
                    candidate_position_camera_depth_code=candidates[0]["camera_depth_code_xyz"] if candidates else None,
                    candidate_surface_normal_camera=plane[0].tolist() if plane else None, learned_axis=axis,
                    success_probability=None, transform_applied=False, elapsed_ms=(perf_counter()-start)*1000)


class Phase8Observations:
    def __init__(self, manifest):
        self.config = json.loads(manifest.read_text())
        self.product = Phase8Product(self.config)
        self.robot = None

    def predict(self, rgb, depth, intrinsics, *, robot_image=None, joints=None):
        perception = self.product.predict(rgb, depth, intrinsics)
        robot = None
        if robot_image is not None:
            if self.robot is None:
                self.robot = Phase6Inference(self.config["robot_manifest"])
                updated = self.config.get("robot_action_checkpoint")
                if updated:
                    state = torch.load(updated, map_location="cpu", weights_only=True)
                    self.robot.model.fusion.load_state_dict(state["model"])
                    if self.config.get("robot_action_scaler"):
                        import joblib

                        self.robot.model.q_action = joblib.load(self.config["robot_action_scaler"])
            robot = self.robot.predict(robot_image, joints)
        return dict(product_observation=perception, robot_observation=robot,
                    cross_sensor_registration="unverified", product_used_in_robot_forecast=False)


def run(manifest, data, split, index, robot_image, joints):
    model = Phase8Observations(manifest)
    dataset = GraspPoseDataset(data, model.config["product_dataset"], split)
    try:
        sample = dataset[index]
        return model.predict(sample["rgb"], sample["depth"], sample["label"]["camera_info"]["camera_intrinsic_param"],
                             robot_image=robot_image, joints=joints)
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
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))
