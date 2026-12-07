"""Measure numeric neighbour changes relative to the earlier FP32 dot-product rule."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import load_data
from behavior_failure_models import FeatureMap, NeighborModel
from pca_practice import save_csv
from softmax_regression import cuda_device


@torch.inference_mode()
def compare(frame, classes, folder, device):
    labels = pd.Index(classes).get_indexer(frame["behavior"])
    rows = []
    for fold in range(1, 6):
        train, held = frame["fold"].ne(fold).to_numpy(), frame["fold"].eq(fold).to_numpy()
        with np.load(folder/f"baseline_fold_{fold}.npz") as f:
            old_scores = f["KNN"]
        with np.load(folder/f"screen_o{fold}_fixed.npz") as f:
            new_scores = f["KNN_euclidean_uniform_k15"]
        disagreement = np.flatnonzero(old_scores.argmax(1) != new_scores.argmax(1))
        if not len(disagreement):
            continue
        rng = np.random.default_rng(42+fold)
        selected = rng.choice(disagreement, min(300, len(disagreement)), replace=False)
        fit = frame.loc[train]
        source = FeatureMap(fit).fit(fit, "F0", device)
        x = source.transform(fit)
        q = source.transform(frame.loc[held].iloc[selected])
        exact = NeighborModel(x, labels[train], "euclidean")
        distances, _ = exact.query(q, 15)
        values = torch.from_numpy(x).to(device)
        norms = values.square().sum(dim=1)
        earlier = []
        for batch in torch.from_numpy(q).to(device).split(128):
            earlier.append(torch.addmm(norms, batch, values.T, beta=1., alpha=-2.)
                           .topk(15, largest=False).indices.cpu().numpy())
        historical_indices = np.concatenate(earlier)
        historical_distance = np.sqrt(np.square(x[historical_indices].astype(float)-q[:, None, :]).sum(axis=2))
        intrinsically_worse = historical_distance.max(axis=1) > distances.max(axis=1)+1e-7
        rows.append(dict(fold=fold, held_rows=int(held.sum()), label_disagreements=len(disagreement),
                         sampled_disagreements=len(q), historically_further_neighbors=int(intrinsically_worse.sum()),
                         median_exact_kth_radius=float(np.median(distances[:, -1])),
                         median_historical_kth_radius=float(np.median(historical_distance.max(axis=1)))))
    save_csv(pd.DataFrame(rows), folder, "knn_numeric_audit.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=2):
        frame, classes = load_data()
        device, _, _ = cuda_device()
        compare(frame, classes, parser.parse_args().output, device)
