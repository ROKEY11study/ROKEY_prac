"""Find separate tabletop objects and suction patches from registered RGB-D."""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from .cell_contract import PLACE, TOP
from .geometry import outward_axis, point_and_normal, valid_depth


# Movements are bounded by the arm's workspace and the tabletop footprint.
STRIDE = 2
MIN_HEIGHT = .019
MAX_HEIGHT = .18
MAX_TARGETS = 12
PLACE_SLOTS = ((.405, .220), (.524, .220), (.465, .290), (.465, .151))


def inside_xy(x, y):
    return (.22 < x) & (x < .76) & (np.abs(y) < .393)


def placement_area(x, y):
    return (np.abs(x - PLACE[0]) < .145) & (np.abs(y - PLACE[1]) < .12)


def rectangle(points):
    """Find the minimum-area rectangle of a visible surface in the base XY plane."""
    hull = ConvexHull(points)
    edges = np.diff(points[np.r_[hull.vertices, hull.vertices[0]]], axis=0)
    angles = np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (math.pi / 2), 5))
    angles = np.r_[angles, 0.]
    bases = np.stack((np.cos(angles), np.sin(angles), -np.sin(angles), np.cos(angles)), axis=1).reshape(-1, 2, 2)
    local = points @ bases.transpose(0, 2, 1)
    low, high = local.min(axis=1), local.max(axis=1)
    dims = high - low
    index = int(np.argmin(dims.prod(axis=1)))
    yaw = angles[index] + (math.pi / 2 if dims[index, 0] < dims[index, 1] else 0.)
    center = ((low[index] + high[index]) * .5) @ bases[index]
    long, short = np.sort(dims[index])[::-1]
    return center, float(yaw % math.pi), float(long), float(short)


def detect(rgb, depth, camera, camera_to_base, base_offset):
    """Segment elevated surfaces and return bounds, an observable yaw axis and grasp points."""
    rows, cols = np.mgrid[0:depth.shape[0]:STRIDE, 0:depth.shape[1]:STRIDE]
    z = depth[rows, cols]
    base = camera.pixel_to_point(cols, rows, np.where(valid_depth(z), z, 0.)).transpose(1, 2, 0)
    base = base @ camera_to_base.T + base_offset
    x, y, height = base[..., 0], base[..., 1], base[..., 2] - TOP
    support = valid_depth(z) & inside_xy(x, y) & (height > MIN_HEIGHT) & (height < MAX_HEIGHT)
    # Remove the two fixed bin edges. The bin interior stays observable for occupancy tracking.
    for edge_y in (PLACE[1] - .112, PLACE[1] + .112):
        support &= ~((np.abs(x - PLACE[0]) < .118) & (np.abs(y - edge_y) < .011) & (height < .038))
    ids, _ = ndimage.label(support)
    spans = ndimage.find_objects(ids)
    objects, candidates = [], []
    mask = np.zeros(ids.shape, dtype=np.uint8)
    for index, span in enumerate(spans, 1):
        if span is None:
            continue
        blob = ids[span] == index
        points = base[span][blob]
        if len(points) < 45:
            continue
        low, high = np.quantile(points, [.01, .99], axis=0)
        top = float(np.quantile(points[:, 2], .85))
        height_m = top - TOP
        if not (.024 < height_m < MAX_HEIGHT) or min(high[:2] - low[:2]) < .019:
            continue
        surface = points[points[:, 2] > top - .008]
        if len(surface) < 25:
            continue
        try:
            center, yaw, length, width = rectangle(surface[:, :2])
        except QhullError:
            continue
        if not (.022 < width <= length < .155):
            continue
        group = len(objects)
        mask_view = mask[span]
        mask_view[blob] = 255
        # A near-square silhouette makes long-axis orientation ambiguous. A good rectangle fit
        # also matters so that a symmetric cylinder does not get a spurious orientation.
        area = ConvexHull(surface[:, :2]).volume
        yaw_observable = length / width >= 1.12 and area / (length * width) >= .85
        object_center = [float(center[0]), float(center[1]), TOP + height_m / 2]
        objects.append(dict(id=group, center=object_center, yaw_rad=yaw if yaw_observable else None,
                            height_m=height_m, size_m=[length + .004, width + .004, height_m],
                            bounds_xyxy=[*low[:2].tolist(), *high[:2].tolist()],
                            rgb_median=np.median(rgb[rows[span][blob], cols[span][blob]], axis=0).tolist(),
                            in_drop_area=bool(placement_area(*center))))
        flat_surface = blob & (base[span][..., 2] > top - .008)
        padded = np.pad(flat_surface, 1)
        clearance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        safe_y, safe_x = np.nonzero(clearance >= 3)
        order = np.argsort(-clearance[safe_y, safe_x], kind="stable")
        chosen = []
        for loc in order:
            yy, xx = safe_y[loc], safe_x[loc]
            u, v = int(cols[span][yy, xx]), int(rows[span][yy, xx])
            if any((u - a) ** 2 + (v - b) ** 2 < 10**2 for a, b in chosen):
                continue
            try:
                pt, normal = point_and_normal(depth, camera, u, v)
            except ValueError:
                continue
            normal = camera_to_base @ normal
            if normal[2] < .87:
                continue
            p = camera_to_base @ pt + base_offset
            chosen.append((u, v))
            candidates.append(dict(uv=[u, v], xyz=p.tolist(), axis=(-normal).tolist(),
                                   source="tabletop_rgbd", object_id=group,
                                   clearance_px=float(STRIDE * clearance[yy, xx])))
            if len(chosen) == 3:
                break
        if len(objects) == MAX_TARGETS:
            break
    mask = np.repeat(np.repeat(mask, STRIDE, axis=0), STRIDE, axis=1)[:depth.shape[0], :depth.shape[1]]
    return objects, candidates, mask


def inside_polygon(u, v, polygon):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        return False
    following = np.roll(points, -1, axis=0)
    crosses = (points[:, 1] > v) != (following[:, 1] > v)
    a, b = points[crosses], following[crosses]
    return bool(np.count_nonzero(u < a[:, 0] + (v - a[:, 1]) * (b[:, 0] - a[:, 0])
                                 / (b[:, 1] - a[:, 1])) % 2)


def associate_model(product, depth, camera, rot, shift, objects, *, localization_only=False):
    """Associate model predictions with an observed 3D instance in either ML route."""
    candidates = []
    learned_axis = product.get("learned_axis")
    if learned_axis is None:
        return candidates
    for index, candidate in enumerate(product["candidates"][:5]):
        u, v = candidate["uv"]
        if localization_only:
            if not any(inside_polygon(u, v, polygon) for polygon in product["instance_polygons"]):
                continue
            category, score, source = None, None, "tabletop_ml_localization"
        else:
            boxes = [box for box in product["product_categories"]
                     if box["bbox"][0] <= u <= box["bbox"][2] and box["bbox"][1] <= v <= box["bbox"][3]]
            if not boxes:
                continue
            box = max(boxes, key=lambda item: item["score"])
            category, score, source = box["product"], box["score"], "tabletop_ml"
        try:
            pt, normal = point_and_normal(depth, camera, u, v)
            p = rot @ pt + shift
            axis = rot @ (outward_axis(learned_axis["axis_camera"], normal) if index == 0 else -normal)
        except (ValueError, KeyError, TypeError):
            continue
        if not inside_xy(*p[:2]) or axis[2] > -.87:
            continue
        matches = []
        for obj in objects:
            x1, y1, x2, y2 = obj["bounds_xyxy"]
            if x1 - .004 <= p[0] <= x2 + .004 and y1 - .004 <= p[1] <= y2 + .004:
                matches.append(obj)
        if len(matches) != 1:
            continue
        candidates.append(dict(uv=[u, v], xyz=p.tolist(), axis=axis.tolist(), source=source,
                               object_id=matches[0]["id"], product=category, score=score))
    return candidates
