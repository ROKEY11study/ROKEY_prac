"""Offline product perception preview, with no robot command interface."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from PIL import Image
import torch
from torch.nn import functional as F
from ultralytics import YOLO

from aihub_suction_data import GraspPoseDataset
from aihub_suction_mask_fusion import rasterize
from aihub_suction_rgbd_pilot import SuctionPilot
from aihub_suction_surface import neighborhood


def backproject_depth_code(depth, pixel, intrinsics):
    u, v = pixel
    x, y = round(u), round(v)
    h, w = depth.shape
    if not (0 <= x < w and 0 <= y < h):
        return None
    window = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
    valid = window[window > 0]
    if not len(valid):
        return None
    z = float(np.median(valid))
    return [(u - intrinsics["cx"]) * z / intrinsics["fx"],
            (v - intrinsics["cy"]) * z / intrinsics["fy"], z]


def encode_region(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask.ravel(), False]))
    starts, ends = edges.reshape(-1, 2).T
    return {"shape": list(mask.shape), "positive_runs": np.c_[starts, ends - starts].tolist()}


def load_product_checkpoints(segmentation, heatmap, preprocessing):
    detector = YOLO(str(segmentation))
    head = SuctionPilot("early").cuda().eval()
    checkpoint = torch.load(heatmap, weights_only=True, map_location="cpu")
    head.load_state_dict(checkpoint["model"])
    scale = float(preprocessing.read_text().split("=")[1])
    return detector, head, scale



def load_preview_models(results):
    return load_product_checkpoints(
        results / "product_yolo_seg/fit/weights/best.pt",
        results / "rgbd_early.pt",
        results / "rgbd_pilot_preprocessing.txt",
    )


@torch.inference_mode()
def preview_product(rgb, depth, intrinsics, models, *, sample_id=None, mask_candidate=None, region_model=None):
    """Inspect an aligned product RGB-D pair in its native image coordinates."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H by W by 3 uint8 RGB image")
    if depth.dtype != np.uint16 or depth.shape != rgb.shape[:2]:
        raise ValueError("Expected a matching H by W uint16 depth image")
    h, w = rgb.shape[:2]
    detector, head, scale = models
    start=perf_counter()
    bgr = rgb[:, :, ::-1].copy()
    high_resolution_masks = mask_candidate is None
    result = detector.predict(bgr, imgsz=512, conf=.25, max_det=20, device=0, verbose=False,
                              retina_masks=high_resolution_masks)[0]
    image = torch.from_numpy(np.array(Image.fromarray(rgb).resize((128,128),Image.Resampling.BILINEAR))).cuda()
    shade = torch.from_numpy(np.array(Image.fromarray(depth).resize((128,128),Image.Resampling.NEAREST),
                                     dtype=np.float32)).cuda()
    x = image.permute(2, 0, 1)[None].float() / 255
    candidate_source = "rgbd_heatmap_constrained_by_segmentation"
    if mask_candidate is not None:
        point_detector, point_head, point_scale = mask_candidate
        proposal = result
        if point_detector is not detector:
            proposal = point_detector.predict(bgr, imgsz=512, conf=.25, max_det=20, device=0,
                                              verbose=False)[0]
        mask = rasterize(proposal.masks.xy if proposal.masks is not None else (), w, h)
        visible = bool(mask.any())
        features = torch.stack(((shade / point_scale).clamp(0, 3), shade.gt(0)))[None]
        _, heatmap = point_head(x, features, torch.as_tensor(mask, device="cuda").float()[None, None])
        candidate_source = "rgbd_with_predicted_product_mask"
    else:
        display_depth = torch.stack(((shade / scale).clamp(0, 3), shade.gt(0)))[None]
        _, heatmap = head(x, display_depth)
        heatmap = heatmap.reshape(16, 16)
        visible = False
        if result.masks is not None:
            allowed = F.adaptive_max_pool2d(result.masks.data.float().amax(0)[None, None], (16, 16))[0, 0] > 0
            visible = bool(allowed.any())
            if visible:
                heatmap = heatmap.masked_fill(~allowed, -torch.inf)
    idx = int(heatmap.flatten().argmax())
    u = int((idx % 16 + .5) * w / 16)
    v = int((idx // 16 + .5) * h / 16)
    plane = neighborhood(depth, intrinsics, u, v, 15) if visible else None
    xyz = backproject_depth_code(depth, (u, v), intrinsics) if visible else None
    region = None
    if region_model is not None and mask_candidate is not None:
        net, region_scale = region_model
        dz = torch.stack(((shade / region_scale).clamp(0, 3), shade.gt(0)))[None]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(torch.cat((x, dz), dim=1))[0]
        region = encode_region(logits.ge(0).cpu().numpy() & mask.astype(bool))
    contours = [contour.tolist() for contour in result.masks.xy] if result.masks is not None else []
    torch.cuda.synchronize()
    return dict(sample_id=sample_id,mode="offline_candidate_preview",
                input=["product_rgb","product_depth","camera_intrinsics"],
                detection_boxes=result.boxes.xyxy.cpu().tolist(),detection_scores=result.boxes.conf.cpu().tolist(),
                instance_polygons=contours, suction_region=region,
                pixel_candidate=[u,v] if visible else None,
                candidate_position_camera_depth_code=xyz,
                point_candidate_source=candidate_source,
                candidate_surface_normal_camera=plane[0].tolist() if plane is not None else None,
                surface_residual_raw=float(plane[1]) if plane is not None else None,
                success_probability=None,transform_applied=False,elapsed_ms=(perf_counter()-start)*1000)


def run(data, results, split, index):
    dataset = GraspPoseDataset(data, results / "manifest.parquet", split)
    sample = dataset[index]
    intrinsics = sample["label"]["camera_info"]["camera_intrinsic_param"]
    return preview_product(
        sample["rgb"], sample["depth"], intrinsics, load_preview_models(results),
        sample_id=sample["sample_id"],
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("--split",default="val")
    p.add_argument("--index",type=int,default=8)
    print(json.dumps(run(**vars(p.parse_args())),ensure_ascii=False,indent=2,allow_nan=False))
