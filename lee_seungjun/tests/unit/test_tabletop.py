"""Synthetic contact-free unit cases for the RGB-D workspace and candidate contracts."""
import math

import numpy as np

from suction_sim.geometry import Camera
from suction_sim.tabletop import associate_model, detect


def scene(centers):
    camera = Camera(fx=380., fy=380., cx=160., cy=120.)
    rotation = np.diag([1., -1., -1.])
    translation = np.array([.49, 0., .72])
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.full((240, 320), .86, dtype=np.float32)
    rows, cols = np.indices(depth.shape)
    xy = rotation @ camera.pixel_to_point(cols, rows, np.full_like(depth, .79)).reshape(3, -1)
    x, y = xy[:2].reshape(2, *depth.shape) + translation[:2, None, None]
    for i, (cx, cy, yaw) in enumerate(centers):
        a, b = x - cx, y - cy
        shape = ((np.abs(a * np.cos(yaw) + b * np.sin(yaw)) < .047)
                 & (np.abs(-a * np.sin(yaw) + b * np.cos(yaw)) < .028))
        depth[shape] = .79
        rgb[shape] = [80 + i * 20, 143, 104]
    return rgb, depth, camera, rotation, translation


def test_objects_follow_new_pose_outside_original_tray():
    centers = [(0.52, .03, .42), (.40, -.22, -.60), (.55, .22, .11)]
    objects, candidates, silhouette = detect(*scene(centers))
    assert len(objects) == 3 and candidates and silhouette.any()
    for x, y, yaw in centers:
        match = min(objects, key=lambda obj: math.dist(obj["center"][:2], (x, y)))
        assert math.dist(match["center"][:2], (x, y)) < .009
        assert abs((match["yaw_rad"] - yaw + math.pi / 2) % math.pi - math.pi / 2) < .13
        assert match["in_drop_area"] == (y > .12)
    moved, _, _ = detect(*scene([(.53, -.045, -.2), centers[1], centers[2]]))
    assert not any(math.dist(obj["center"][:2], centers[0][:2]) < .03 for obj in moved)


def test_rejects_missing_or_invalid_depth_and_requires_an_actual_yolo_detection():
    rgb, depth, camera, rotation, translation = scene([(.49, 0., .42)])
    objects, geometric, _ = detect(rgb, depth, camera, rotation, translation)
    assert len(objects) == 1 and geometric
    u, v = geometric[0]["uv"]
    product = {"candidates": [{"uv": [u, v]}], "learned_axis": {"axis_camera": [0., 0., -1.]},
               "product_categories": []}
    args = depth, camera, rotation, translation, objects
    assert associate_model(product, *args) == []
    product["product_categories"] = [{"bbox": [u - 5, v - 5, u + 5, v + 5],
                                      "product": "observed", "score": .8}]
    result = associate_model(product, *args)
    assert len(result) == 1
    assert result[0]["object_id"] == objects[0]["id"]
    assert result[0]["xyz"] == geometric[0]["xyz"]
    product["product_categories"] = []
    product["instance_polygons"] = [[[u - 4, v - 4], [u + 4, v - 4],
                                     [u + 4, v + 4], [u - 4, v + 4]]]
    localized = associate_model(product, *args, localization_only=True)
    assert len(localized) == 1 and localized[0]["product"] is None
    product["instance_polygons"] = []
    assert associate_model(product, *args, localization_only=True) == []
    depth.fill(np.nan)
    assert associate_model(product, *args) == []
    assert detect(rgb, depth, camera, rotation, translation)[:2] == ([], [])
