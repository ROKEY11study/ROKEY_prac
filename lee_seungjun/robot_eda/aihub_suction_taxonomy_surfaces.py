"""Measure product box F1 by packaging and by local depth surface geometry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from aihub_suction_data import ZipMembers
from aihub_suction_taxonomy_evaluate import rates
from aihub_suction_yolo import polygons, valid_polygon


def geometry(depth, parts, camera):
    h, w = depth.shape
    contours = [np.rint(poly * [w-1, h-1]).astype(np.int32) for poly in parts]
    corners = np.concatenate(contours)
    lo, hi = corners.min(0), corners.max(0)
    width, height = hi - lo + 1
    if min(width, height) < 16:
        return np.nan, np.nan, 0
    mask = np.zeros((height+2, width+2), np.uint8)
    for part in contours:
        cv2.fillPoly(mask, [part-lo+1], 1)
    margin = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    y, x = np.unravel_index(margin.argmax(), margin.shape)
    radius = min(24, int(margin[y, x]) - 2)
    if radius < 7:
        return np.nan, np.nan, 0
    u, v = [x, y] + lo - 1
    offsets = np.rint(np.linspace(-radius, radius, 13)).astype(int)
    yy, xx = np.meshgrid(v+offsets, u+offsets, indexing="ij")
    select = (xx-u)**2 + (yy-v)**2 <= radius**2
    xx, yy = xx[select], yy[select]
    z = depth[yy, xx].astype(float)
    valid = z > 0
    if valid.mean() < .8 or valid.sum() < 60:
        return np.nan, np.nan, int(valid.sum())
    x = (xx[valid]-camera["cx"]) * z[valid] / camera["fx"]
    y = (yy[valid]-camera["cy"]) * z[valid] / camera["fy"]
    cloud = np.c_[x, y, z[valid]]
    centered = cloud - np.median(cloud, axis=0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    local = centered @ basis.T
    span = np.linalg.norm(np.ptp(local[:, :2], axis=0))
    if span <= 0:
        return np.nan, np.nan, len(cloud)
    a, b, target = (local/span).T
    affine = np.c_[np.ones(len(a)), a, b]
    quadratic = np.c_[affine, a*a, a*b, b*b]
    sample_index = np.arange(len(a))
    hold = sample_index % 3 == 0
    fit = ~hold
    plane = np.linalg.lstsq(affine[fit], target[fit], rcond=None)[0]
    curve = np.linalg.lstsq(quadratic[fit], target[fit], rcond=None)[0]
    plane_error = float(np.sqrt(np.square(affine[hold] @ plane - target[hold]).mean()))
    curved_error = float(np.sqrt(np.square(quadratic[hold] @ curve - target[hold]).mean()))
    return plane_error, 1-curved_error/max(plane_error, 1e-9), len(cloud)


def depth_shard(data, block, path):
    if path.is_file():
        return pd.read_parquet(path)
    store = ZipMembers(data, capacity=1)
    records = []
    try:
        for row in block.sort_values("depth_member_id").itertuples(index=False):
            raw = store.read(row.depth_archive_path, row.depth_member_id, row.depth_archive_member)
            with Image.open(BytesIO(raw)) as image:
                depth = np.asarray(image)
            camera = json.loads(row.intrinsics)
            for ordinal, obj in enumerate(json.loads(row.objects)):
                parts = [unit for poly in polygons(obj.get("segmentation_points"))
                         if (unit := valid_polygon(poly, row.width, row.height)) is not None]
                if parts:
                    residual, benefit, support = geometry(depth, parts, camera)
                    records.append(dict(sample_id=row.sample_id, position=row.position, ordinal=ordinal,
                                        residual=residual, quadratic_error_reduction=benefit, valid_points=support))
    finally:
        store.close()
    result = pd.DataFrame(records)
    tmp = path.with_suffix(".tmp")
    result.to_parquet(tmp, index=False)
    tmp.replace(path)
    return result


def extract(data, frame, destination, workers):
    destination.mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(depth_shard, data, block, destination / f"{i:04}.parquet")
                   for i, (_, block) in enumerate(frame.groupby("depth_archive_path"))]
        return pd.concat([future.result() for future in futures], ignore_index=True)


def grouped_boxes(table, field, type_, model):
    rows = []
    for group, subset in table.groupby(field):
        tp, fp, fn = (int(subset[key].sum()) for key in ("tp", "fp", "fn"))
        rows.append(dict(model=model, grouping=type_, group=group, images=len(subset), objects=tp+fn, tp=tp, fp=fp, fn=fn,
                         **rates(tp, fp, fn)))
    return rows


def run(data, output, workers, held_budget, features_only=False):
    cv2.setNumThreads(1)
    work = output / "product_taxonomy"
    train_cohort = pd.read_parquet(work / "train_cohort.parquet").sample(n=400, random_state=62)
    fields = ["sample_id", "objects", "width", "height", "depth_archive_path", "depth_archive_member", "depth_member_id", "intrinsics"]
    manifest = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=fields,
                               filters=[("modality", "=", "product"), ("research_split", "=", "train")])
    fit = train_cohort.merge(manifest, on="sample_id", validate="one_to_one").assign(position=-1)
    held = pd.read_parquet(work / "held/cohort.parquet").query("scored_image").sample(n=held_budget, random_state=62)
    if len(fit) != 400 or fit.group_id.isin(held.group_id).any():
        raise ValueError("The fit and held geometry cohorts must be disjoint")
    train = extract(data, fit, work / "surface_train_shards", workers)
    test = extract(data, held, work / f"surface_held_{held_budget}_shards", workers)
    cuts = train.residual.dropna().quantile([.40, .75]).tolist()
    surface = np.full(len(test), "ambiguous", dtype=object)
    surface[test.residual.isna()] = "insufficient_depth"
    surface[test.residual.le(cuts[0])] = "plane_like"
    surface[test.residual.ge(cuts[1]) & test.quadratic_error_reduction.ge(.25)] = "curve_like"
    test = test.assign(surface=surface)
    test.to_parquet(work / "surface_test_objects.parquet", index=False)
    (work / "surface_protocol.json").write_text(json.dumps(dict(train_images=len(fit), held_images=len(held),
        labeled_train_patches=int(train.residual.notna().sum()), plane_max_residual=cuts[0], curve_min_residual=cuts[1],
        min_quadratic_gain=.25, seed=62), indent=2)+"\n")
    if features_only:
        print(test.surface.value_counts().to_string(), flush=True)
        return
    support = test.groupby(["position", "surface"]).size().unstack(fill_value=0)
    dominant = support.idxmax(axis=1).where(support.max(axis=1) > support.sum(axis=1)/2, "mixed")
    results, recalls = [], []
    for model in ("class_agnostic", "multiclass"):
        scenes = pd.read_parquet(work / f"{model}_scene_counts.parquet")
        instances = pd.read_parquet(work / f"{model}_object_counts.parquet")
        surface_scene = scenes.join(dominant.rename("surface"), on="position", how="inner")
        results += grouped_boxes(scenes, "package", "packaging_scene", model)
        results += grouped_boxes(surface_scene, "surface", "dominant_depth_surface_scene", model)
        pure = support.idxmax(axis=1).where(support.max(axis=1) == support.sum(axis=1), "mixed")
        pure_scene = scenes.join(pure.rename("surface"), on="position", how="inner")
        results += grouped_boxes(pure_scene.loc[pure_scene.surface.ne("mixed")], "surface", "uniform_depth_surface_scene", model)
        matched = instances.merge(test[["position", "ordinal", "surface"]], on=["position", "ordinal"], validate="one_to_one")
        for field, subset in (("package", instances), ("surface", matched)):
            for category, block in subset.groupby(field):
                recalls.append(dict(model=model, attribute=field, value=category, objects=len(block),
                                    recalled=int(block.detected.sum()), recall=block.detected.mean()))
    report = pd.DataFrame(results)
    report.to_csv(work / "packaging_surface_f1.csv", index=False)
    report.to_parquet(work / "packaging_surface_f1.parquet", index=False)
    pd.DataFrame(recalls).to_csv(work / "packaging_surface_object_recall.csv", index=False)
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--held-budget", type=int, default=2400)
    parser.add_argument("--features-only", action="store_true")
    run(**vars(parser.parse_args()))
