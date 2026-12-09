"""Compare local PCA and RANSAC using the same verified Depth neighborhoods."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from aihub_suction_data import GraspPoseDataset
from aihub_suction_surface import neighbor_points


def ransac(points, rng, tolerance=2.0, trials=48):
    samples = np.array([rng.choice(len(points), 3, replace=False) for _ in range(trials)])
    first, second, third = points[samples].transpose(1, 0, 2)
    normals = np.cross(second - first, third - first)
    sizes = np.linalg.norm(normals, axis=1)
    good = sizes > 1e-7
    if not good.any():
        return None
    first = first[good]
    normals = normals[good] / sizes[good, None]
    residual = np.abs(normals @ points.T - (normals * first).sum(axis=1)[:, None])
    votes = residual <= tolerance
    best = votes.sum(axis=1).argmax()
    if votes[best].sum() < 20:
        return None
    return points[votes[best]]


def pca(points, center):
    eig, axes = np.linalg.eigh(np.cov(points.T))
    normal = axes[:, 0]
    if normal @ center > 0:
        normal = -normal
    return normal, float(np.sqrt(max(eig[0], 0)))


def run(root, output):
    manifest = pd.read_parquet(output / "manifest_rgbd_verified.parquet")
    candidates = manifest.loc[manifest.modality.eq("product") & manifest.research_split.eq("val") &
                              manifest.grasp_success.eq(1)]
    subset = candidates.sample(frac=1, random_state=617).drop_duplicates("group_id").head(450)
    subset = subset.sort_values(["depth_archive_path", "depth_member_id"])
    dataset = GraspPoseDataset(root, subset, "val")
    rows = []
    rng = np.random.default_rng(42)
    start = perf_counter()
    for item in dataset:
        label = item["label"]
        pose = label["grip_data"]["grip_3d_pose"]
        point = label["grip_data"]["grip_2d_pose"]
        intrinsics = label["camera_info"]["camera_intrinsic_param"]
        u, v = round(point["x"]), round(point["y"])
        normal_reference = np.array([pose[k] for k in ("roll", "pitch", "yaw")], dtype=float)
        rotation = np.asarray(label["robot_tf"]["rotation_3x3"]).reshape(3, 3)
        target = rotation.T @ normal_reference
        target /= np.linalg.norm(target)
        result = neighbor_points(item["depth"], intrinsics, u, v, 23)
        if result is None:
            continue
        points, center, valid_fraction = result
        inliers = ransac(points, rng)
        for name, inlier_points in (("local_pca", points), ("ransac_refit", inliers)):
            if inlier_points is None:
                continue
            normal, fit_residual = pca(inlier_points, center)
            alignment = float(np.clip(normal @ target, -1, 1))
            residual_all = np.abs((points - inlier_points.mean(axis=0)) @ normal)
            rows.append(dict(sample_id=item["sample_id"], group_id=item["group_id"], method=name,
                             axis_angle_deg=np.degrees(np.arccos(abs(alignment))),
                             directed_angle_deg=np.degrees(np.arccos(alignment)),
                             fit_residual_raw=fit_residual, median_full_residual_raw=np.median(residual_all),
                             inlier_fraction=len(inlier_points)/len(points),
                             valid_depth_fraction=valid_fraction))
    dataset.store.close()
    details = pd.DataFrame(rows)
    details.to_parquet(output / "robust_surface_errors.parquet", index=False)
    table = details.groupby("method").agg(groups=("group_id", "size"),
        mean_axis_angle=("axis_angle_deg", "mean"), median_axis_angle=("axis_angle_deg", "median"),
        median_full_residual=("median_full_residual_raw", "median"),
        mean_inlier_fraction=("inlier_fraction", "mean")).reset_index()
    table.to_csv(output / "robust_surface_comparison.csv", index=False)
    table.to_parquet(output / "robust_surface_comparison.parquet", index=False)

    paired = details.pivot(index="group_id", columns="method", values="axis_angle_deg").dropna()
    gain = paired.local_pca.to_numpy() - paired.ransac_refit.to_numpy()
    resampled = rng.integers(0, len(gain), size=(3000, len(gain)))
    lo, hi = np.quantile(gain[resampled].mean(axis=1), [.025, .975])
    result = pd.DataFrame([dict(requested_groups=len(subset), paired_groups=len(gain),
                                mean_angle_improvement=gain.mean(), ci95_low=lo, ci95_high=hi,
                                seconds=perf_counter()-start)])
    result.to_csv(output / "robust_surface_bootstrap.csv", index=False)
    print(table.to_string(index=False), result.to_string(index=False), sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
