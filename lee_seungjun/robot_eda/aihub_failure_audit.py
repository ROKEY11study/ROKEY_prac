"""Freeze rare-event operating points on Validation and group-bootstrap test counts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from aihub_fusion_followup import Fusion, load_rgb, scores, thresholds, operating
from aihub_state_pairs import FAILURE, JOINTS


def interval(truth, alarm, videos):
    _, inverse = np.unique(videos, return_inverse=True)
    matrix = np.zeros((inverse.max() + 1, 2, 2), dtype=int)
    np.add.at(matrix, (inverse, truth.astype(int), alarm.astype(int)), 1)
    rng = np.random.default_rng(42)
    results = []
    for _ in range(1000):
        sample = matrix[rng.integers(len(matrix), size=len(matrix))].sum(0)
        tn, fp, fn, tp = sample.ravel()
        results.append((tp / max(tp + fp, 1), tp / max(tp + fn, 1), fp / max(fp + tn, 1)))
    return {name: np.quantile(np.array(results)[:, i], [.025, .975]).tolist()
            for i, name in enumerate(("precision", "recall", "fpr"))}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(args.source / "full_data/frames.parquet")
    masks = {r: frame.role.eq(r).to_numpy() for r in ("train", "val", "test")}
    runs = json.loads((args.fusion / "locked.json").read_text())
    tab = pd.read_csv(args.fusion / "failure_thresholds.csv")
    classes = runs["classes"]
    transforms = []
    for raw in (frame[JOINTS].to_numpy(np.float32), load_rgb(args.source, frame)):
        scaler = StandardScaler().fit(raw[masks["train"]])
        transforms.append({r: torch.from_numpy(scaler.transform(raw[masks[r]])).cuda()
                           for r in ("val", "test")})
    joints, visual = transforms
    dims = (joints["val"].shape[1], visual["val"].shape[1])
    rows, locked = [], {}
    for label in FAILURE:
        label_id = classes.index(label)
        y = {r: frame.loc[masks[r], "behavior"].eq(label).to_numpy() for r in ("val", "test")}
        candidates = tab[(tab.label == label) & (tab.role == "val")].copy()
        candidates["supported_recall"] = candidates.recall.where(
            candidates.precision.ge(.35) & candidates.fpr.le(.01), 0.)
        candidates["family"] = candidates.model.str.rsplit("_", n=1).str[0]
        order = candidates.groupby("family")[["supported_recall", "ap"]].mean().sort_values(
            ["supported_recall", "ap"], ascending=False)
        family = order.index[0]
        for key in candidates[candidates.family.isin((family, "early_ce"))].model.unique():
            if key.startswith("binary_"):
                q = {r: torch.cat([joints[r], visual[r]], 1) for r in ("val", "test")}
                head = torch.nn.Sequential(torch.nn.Linear(sum(dims), 128), torch.nn.GELU(),
                                           torch.nn.Linear(128, 1)).cuda().eval()
                head.load_state_dict(torch.load(args.fusion / key / "best.pt", weights_only=True))
                with torch.inference_mode():
                    val = head(q["val"]).sigmoid().flatten().cpu().numpy().astype(np.float64)
            else:
                info = runs["models"][key]
                model = Fusion(dims, info["strategy"], len(classes)).cuda()
                model.load_state_dict(torch.load(args.fusion / key / "best.pt", weights_only=True))
                val = scores(model, joints["val"], visual["val"])[:, label_id].astype(np.float64)
            t = thresholds(y["val"], val)
            locked[f"{label}/{key}"] = {"threshold": t, "selected_family": family}
            (args.output / "threshold_lock.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2))
            if key.startswith("binary_"):
                with torch.inference_mode():
                    test = head(q["test"]).sigmoid().flatten().cpu().numpy()
            else:
                test = scores(model, joints["test"], visual["test"])[:, label_id]
            intervals = interval(y["test"], test.astype(np.float64) >= t, frame.loc[masks["test"], "video_id"])
            stats = operating(y["test"], test.astype(np.float64), t)
            rows.append(dict(model=key, label=label, validation_selected=key.rsplit("_", 1)[0]==family,
                             threshold=t, **stats,
                             **{f"{m}_{k}": b[i] for m,b in intervals.items() for i,k in enumerate(("lo","hi"))}))
    pd.DataFrame(rows).to_csv(args.output / "historical_test.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "fusion", "output"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
