"""Audit goal-conditioned pose retrieval on frozen offline work-group pairs."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_suction_predicted_context import JOINTS


MODES = ("joint", "product_filter", "point", "axis", "point_and_axis", "rgbd", "language_aligned_image",
         "joint_distance_metric", "supervised_contrastive")
ALPHAS = (0., .1, .5, 1., 2.)
NEIGHBORS = (1, 5, 10, 20)


def load_pairs(results, output):
    source = output / "predicted_offline_context"
    selected = pd.read_parquet(source / "cohort.parquet")
    products = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=["sample_id", "product_class"])
    pairs = pd.read_parquet(results / "extension/pairs/pairs.parquet")
    frame = (selected.merge(pairs, on=["frame_id_t", "video_id", "role"], validate="one_to_one")
             .merge(products, on="sample_id", validate="one_to_one")
             .merge(pd.read_parquet(source / "predicted_product_features.parquet"), on="sample_id", validate="one_to_one"))
    if len(frame) != len(selected) or frame.group_id.duplicated().any():
        raise ValueError("Expected one row per frozen work group")
    with np.load(results / "phase6/live/predictions.npz", allow_pickle=False) as fitted:
        val = pd.DataFrame(fitted["pose"], index=fitted["frame_id"].astype(str), columns=JOINTS)
    oof = [pd.read_parquet(results / f"phase6/oof/pose_oof_{seed}.parquet").set_index("frame_id")[JOINTS]
           for seed in (42, 43)]
    estimated = pd.concat([(oof[0] + oof[1]) / 2, val], verify_integrity=True).reindex(frame.frame_id_t).to_numpy()
    if not np.isfinite(estimated).all():
        raise ValueError("The frozen OOF and deployed estimates must cover every query")
    return frame, estimated


def learned_coordinates(x, pose, labels, fit, mode, seed):
    torch.manual_seed(seed)
    x = torch.tensor(x, dtype=torch.float32)
    pose = torch.tensor(pose, dtype=torch.float32)
    labels = torch.as_tensor(labels)
    model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    for _ in range(18):
        for indices in torch.as_tensor(fit)[torch.randperm(len(fit))].split(64):
            embedding = model(x[indices])
            if mode == "joint_distance_metric":
                target = torch.pdist(pose[indices]) / np.sqrt(pose.shape[1])
                loss = F.smooth_l1_loss(torch.pdist(embedding), target)
            else:
                embedding = F.normalize(embedding)
                logits = (embedding @ embedding.T) / .15
                diagonal = torch.eye(len(indices), dtype=torch.bool)
                positive = (labels[indices, None] == labels[None, indices]) & ~diagonal
                log_prob = logits - torch.logsumexp(logits.masked_fill(diagonal, -torch.inf), dim=1, keepdim=True)
                count = positive.sum(1)
                loss = -((log_prob * positive).sum(1) / count.clamp_min(1)).sum() / count.gt(0).sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        features = model(x)
        if mode == "supervised_contrastive":
            features = F.normalize(features)
        return features.numpy()


def geometry_distances(left, right, axis=False):
    validity = left[:, None, -1].astype(bool) & right[None, :, -1].astype(bool)
    if not axis:
        return np.where(validity, cdist(left[:, :-1], right[:, :-1]) / np.sqrt(2), 0.)
    # The squared inner product of unit axes equals the trace of their projector product.
    scaled_left = left[:, :-1] * [1, 2, 2, 1, 2, 1]
    agreement = np.clip(scaled_left @ right[:, :-1].T, 0, 1)
    return np.where(validity, np.arccos(np.sqrt(agreement)) / (np.pi / 2), 0.)


def feature_distances(frame, estimated, fit, queries, sensor, seed):
    measured = frame[[f"{j}_t" for j in JOINTS]].to_numpy()
    standard = StandardScaler().fit(measured[fit])
    gallery_q = standard.transform(measured)
    query_q = gallery_q if sensor == "measured" else standard.transform(estimated)
    target_pose = cdist(gallery_q[queries], gallery_q[fit]) / np.sqrt(len(JOINTS))
    joint = cdist(query_q[queries], gallery_q[fit]) / np.sqrt(len(JOINTS))
    point, axis = (np.stack(frame[f"prod_{field}"]) for field in ("point", "axis"))
    location = geometry_distances(point[queries], point[fit])
    direction = geometry_distances(axis[queries], axis[fit], axis=True)
    condition = {"point": location, "axis": direction, "point_and_axis": (location + direction) / 2}
    image = np.c_[np.stack(frame.prod_rgb), np.stack(frame.prod_depth), np.stack(frame.prod_mask)]
    image = StandardScaler().fit(image[fit]).transform(image).clip(-8, 8)
    text_image = np.stack(frame.prod_caption)
    condition["rgbd"] = cdist(image[queries], image[fit]) / np.sqrt(image.shape[1])
    condition["language_aligned_image"] = np.nan_to_num(cdist(text_image[queries], text_image[fit], "cosine"))
    labels = pd.factorize(frame.behavior_t)[0]
    for mode in ("joint_distance_metric", "supervised_contrastive"):
        embedding = learned_coordinates(np.c_[image, text_image], gallery_q, labels, fit, mode, seed)
        condition[mode] = cdist(embedding[queries], embedding[fit])
    return joint, target_pose, condition


def ranks(frame, fit, queries, joint, condition, mode, weight):
    ranking = joint
    if mode == "product_filter":
        classes = frame.product_class.to_numpy()
        matches = classes[queries, None] == classes[None, fit]
        ranking = joint + (~matches) * (joint.max(axis=1, keepdims=True) + 1)
    elif mode != "joint" and weight:
        ranking = joint + weight * condition[mode]
    return np.argsort(ranking, axis=1, kind="stable")[:, :max(NEIGHBORS)], ranking


def forecast(ranking, indices, target):
    distances = np.take_along_axis(ranking, indices, axis=1)
    weights = 1 / np.maximum(distances, 1e-5)
    weights /= weights.sum(axis=1, keepdims=True)
    return (target[indices] * weights[:, :, None]).sum(axis=1)


def run(results, output):
    torch.set_num_threads(2)
    frame, estimated = load_pairs(results, output)
    delta = frame[[f"delta_{j}" for j in JOINTS]].to_numpy()
    train = np.flatnonzero(frame.role.eq("train"))
    val = np.flatnonzero(frame.role.eq("val"))
    candidates = {(mode, weight, k) for mode in MODES
                  for weight in ((0.,) if mode in ("joint", "product_filter") else ALPHAS) for k in NEIGHBORS}
    scores, details, selection = [], [], []
    for sensor in ("estimated", "measured"):
        losses = {key: [] for key in candidates}
        for fold, (gallery, query) in enumerate(GroupKFold(3).split(train, groups=frame.group_id.iloc[train])):
            fit, held = train[gallery], train[query]
            joint, _, condition = feature_distances(frame, estimated, fit, held, sensor, 42 + fold)
            for mode, weight in sorted({key[:2] for key in candidates}):
                order, dist = ranks(frame, fit, held, joint, condition, mode, weight)
                for k in NEIGHBORS:
                    predicted = forecast(dist, order[:, :k], delta[fit])
                    losses[(mode, weight, k)].append(np.square(predicted - delta[held]).mean())
        fit, held = train, val
        joint, truth, condition = feature_distances(frame, estimated, fit, held, sensor, 42)
        target = np.argsort(truth, axis=1, kind="stable")[:, :max(NEIGHBORS)]
        behavior = frame.behavior_t.to_numpy()
        point = np.stack(frame.prod_point)
        axis = np.stack(frame.prod_axis)
        for mode in MODES:
            trials = [(np.sqrt(np.mean(loss)), weight, k) for (name, weight, k), loss in losses.items() if name == mode]
            cv_rmse, weight, k = min(trials)
            selection.extend(dict(sensor=sensor, mode=mode, weight=w, k=n, cv_rmse=value) for value, w, n in trials)
            times = []
            for i in range(len(held)):
                started = perf_counter()
                one = {mode: condition[mode][i:i+1]} if mode in condition else {}
                ranks(frame, fit, held[i:i+1], joint[i:i+1], one, mode, weight)
                times.append((perf_counter() - started) * 1000)
            order, dist = ranks(frame, fit, held, joint, condition, mode, weight)
            predictions = forecast(dist, order[:, :k], delta[fit])
            mse = np.square(delta[held] - predictions).mean(1)
            nearest = fit[order[:, :10]]
            px_available = point[held, None, -1].astype(bool) & point[nearest, -1].astype(bool)
            ax_available = axis[held, None, -1].astype(bool) & axis[nearest, -1].astype(bool)
            loc = np.linalg.norm(point[held, None, :2] - point[nearest, :2], axis=2)[px_available]
            angle = np.rad2deg(geometry_distances(axis[held], axis[fit], axis=True)[np.arange(len(held))[:, None],
                                                                                   order[:, :10]] * np.pi / 2)[ax_available]
            overlap = {n: np.array([len(np.intersect1d(a[:n], b[:n])) / n for a, b in zip(order, target)])
                       for n in NEIGHBORS}
            pose_error = np.take_along_axis(truth, order[:, :10], axis=1).mean(1)
            behavior_match = (behavior[held, None] == behavior[nearest]).mean(1)
            details.append(pd.DataFrame(dict(group_id=frame.group_id.iloc[held].to_numpy(), sensor=sensor, mode=mode,
                                             mse=mse, overlap10=overlap[10], pose_error=pose_error,
                                             behavior_agreement=behavior_match)))
            scores.append(dict(sensor=sensor, mode=mode, weight=weight, k=k, cv_rmse=cv_rmse, train=len(fit), val=len(held),
                               rmse=np.sqrt(mse.mean()), pose_error_top10=pose_error.mean(),
                               behavior_match_top10=behavior_match.mean(),
                               point_distance_pairs=len(loc), point_distance_top10=np.mean(loc) if len(loc) else np.nan,
                               axis_angle_pairs=len(angle), axis_angle_top10=np.mean(angle) if len(angle) else np.nan,
                               rank_only_p50_ms=np.median(times),
                               **{f"id_overlap_{n}": value.mean() for n, value in overlap.items()}))
    destination = output / "joint_retrieval_verified"
    destination.mkdir(exist_ok=True)
    summary = pd.DataFrame(scores)
    summary.to_csv(destination / "metrics.csv", index=False)
    summary.to_parquet(destination / "metrics.parquet", index=False)
    measurements = pd.concat(details, ignore_index=True)
    measurements.to_parquet(destination / "query_errors.parquet", index=False)
    pd.DataFrame(selection).to_csv(destination / "group_cv.csv", index=False)
    comparisons = []
    rng = np.random.default_rng(42)
    for sensor, section in measurements.groupby("sensor"):
        base = section.loc[section['mode'].eq('joint')].set_index('group_id')
        draws = rng.integers(len(base), size=(3000, len(base)))
        for mode in MODES[1:]:
            variant = section.loc[section['mode'].eq(mode)].set_index('group_id').reindex(base.index)
            lift = np.sqrt(base.mse.to_numpy()[draws].mean(1)) - np.sqrt(variant.mse.to_numpy()[draws].mean(1))
            lo, hi = np.quantile(lift, [.025, .975])
            comparisons.append(dict(sensor=sensor, mode=mode, groups=len(base), improvement=base.mse.mean()**.5-
                                    variant.mse.mean()**.5, ci95_low=lo, ci95_high=hi))
    pd.DataFrame(comparisons).to_csv(destination / "paired_bootstrap.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
