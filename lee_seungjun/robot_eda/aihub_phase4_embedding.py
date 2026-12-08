"""Compare action-guided and pose-guided image-to-joint retrieval."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from aihub_fusion_followup import load_rgb
from aihub_metric_followup import objective
from aihub_state_pairs import JOINTS


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source / "full_data/frames.parquet")
    fit = frame.role.eq("train").to_numpy()
    rng = np.random.default_rng(42)
    gallery = rng.choice(np.flatnonzero(fit), 16000, replace=False)
    val = rng.choice(np.flatnonzero(frame.role.eq("val")), 4000, replace=False)
    a, b = rng.integers(len(val), size=(2, 10000))
    rgb = load_rgb(source, frame)
    joint = frame[JOINTS].to_numpy(np.float32)
    rgb_scaler = StandardScaler().fit(rgb[fit])
    q_scaler = StandardScaler().fit(joint[fit])
    rgb = rgb_scaler.transform(rgb)
    joint = q_scaler.transform(joint)
    labels = pd.Categorical(frame.behavior).codes.astype(np.int64)
    joblib.dump(dict(rgb=rgb_scaler, joints=q_scaler), output / "scalers.joblib")
    inputs = torch.from_numpy(rgb[gallery]).cuda()
    joints = torch.from_numpy(joint[gallery]).cuda()
    behavior = torch.from_numpy(labels[gallery]).cuda()
    nearest = NearestNeighbors(n_neighbors=10).fit(joint[gallery])
    oracle = nearest.kneighbors(joint[val], return_distance=False)
    rows = []
    modes = ("joint_oracle", "frozen_rgb", "supcon", "proxy_metric", "pose_distance", "cross_modal", "joint_action")
    for mode in modes:
        if mode in ("joint_oracle", "frozen_rgb"):
            ref, query = (joint if mode == "joint_oracle" else rgb)[gallery], (joint if mode == "joint_oracle" else rgb)[val]
        else:
            torch.manual_seed(42)
            visual = nn.Sequential(nn.Linear(rgb.shape[1], 128), nn.GELU(), nn.Linear(128, 24)).cuda()
            state = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 24)).cuda()
            proxies = nn.Parameter(torch.randn(len(np.unique(labels)), 24, device="cuda"))
            optimizer = torch.optim.AdamW([*visual.parameters(), *state.parameters(), proxies], lr=.002)
            path = output / f"{mode}.pt"
            if path.exists():
                checkpoint = torch.load(path, weights_only=True)
                visual.load_state_dict(checkpoint["visual"])
                state.load_state_dict(checkpoint["state"])
            else:
                for _ in range(12):
                    for idx in torch.randperm(len(joints), device="cuda").split(256):
                        optimizer.zero_grad(set_to_none=True)
                        x, q, y = inputs[idx], joints[idx], behavior[idx]
                        if mode in ("supcon", "proxy_metric"):
                            loss = objective("supervised_contrastive" if mode == "supcon" else mode,
                                             visual, x, y, None, proxies)
                        else:
                            vz = F.normalize(visual(x), dim=1)
                            qz = F.normalize(state(q), dim=1)
                            pose_distance = torch.cdist(q, q)
                            soft_targets = (-pose_distance.square() / .35).softmax(dim=1)
                            similarity = vz @ qz.T / .10
                            loss = (-(soft_targets * similarity.log_softmax(dim=1)).sum(dim=1)
                                    - (soft_targets * similarity.T.log_softmax(dim=1)).sum(dim=1)).mean()/2
                            if mode == "pose_distance":
                                distance_loss = F.smooth_l1_loss(torch.cdist(vz, vz), 2*(1-torch.exp(-pose_distance)))
                                loss = distance_loss + .25 * loss
                            if mode == "joint_action":
                                loss = loss + .3*objective("supervised_contrastive", visual, x, y, None, proxies)
                        loss.backward()
                        optimizer.step()
                pending = path.with_suffix(".tmp")
                torch.save(dict(visual=visual.state_dict(), state=state.state_dict(),
                                optimizer=optimizer.state_dict(), proxies=proxies.detach()), pending)
                pending.replace(path)
            with torch.inference_mode():
                ref = F.normalize((state(joints) if mode in ("pose_distance", "cross_modal", "joint_action")
                                   else visual(inputs)), dim=1).cpu().numpy()
                query = F.normalize(visual(torch.from_numpy(rgb[val]).cuda()), dim=1).cpu().numpy()
        retrieved = NearestNeighbors(n_neighbors=10).fit(ref).kneighbors(query, return_distance=False)
        classes = labels[gallery][retrieved[:, :9]]
        pred = (classes[:, :, None] == np.unique(labels)).sum(axis=1).argmax(axis=1)
        assignments = KMeans(n_clusters=6, n_init=3, random_state=42).fit(ref).predict(query)
        overlaps = (oracle[:, :, None] == retrieved[:, None, :]).any(axis=-1).mean()
        distances = np.linalg.norm(joint[gallery][retrieved] - joint[val, None], axis=-1)
        corr = spearmanr(np.linalg.norm(query[a] - query[b], axis=1),
                         np.linalg.norm(joint[val[a]] - joint[val[b]], axis=1)).statistic
        row = dict(candidate=mode, role="val", gallery=len(gallery), rows=len(val), recall_at_10=overlaps,
                   standardized_pose_distance_at_10=distances.mean(), distance_spearman=corr,
                   knn_macro_f1=f1_score(labels[val], pred, average="macro"),
                   nmi=normalized_mutual_info_score(labels[val], assignments),
                   ari=adjusted_rand_score(labels[val], assignments),
                   silhouette=silhouette_score(query[:1200], assignments[:1200]))
        rows.append(row)
        print(row, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / "embedding.csv", index=False)
    result.to_parquet(output / "embedding.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
