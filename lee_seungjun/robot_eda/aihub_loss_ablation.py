"""Matched loss ablation for visual joint estimation and two-point forecasting."""
import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from aihub_state_pairs import FAILURE, JOINTS

LOSSES = {"mse": nn.MSELoss, "mae": nn.L1Loss,
          "smooth_l1": lambda: nn.SmoothL1Loss(beta=1.0),
          **{f"huber_{v:g}": (lambda d=v: nn.HuberLoss(delta=d))
             for v in (.1, .5, 1., 2., 5.)}}


def inputs(source, task):
    frames = pd.read_parquet(source / "full_data/frames.parquet")
    feature = "rgb_mask" if task == "pose" else "rgb"
    ids, vectors = [], []
    for shard in sorted((source / "full_embedding").glob("*.npz")):
        with np.load(shard) as data:
            ids.append(data["frame_id"])
            vectors.append(data[feature])
    if not np.array_equal(np.concatenate(ids), frames.frame_id.to_numpy(str)):
        raise ValueError("Feature cache is incomplete or out of order")
    vectors = np.concatenate(vectors).astype(np.float32)
    if task == "pose":
        return frames, vectors, frames[JOINTS].to_numpy(np.float32), None, frames.behavior.isin(FAILURE)
    pairs = pd.read_parquet(source / "pairs/pairs.parquet")
    by_id = pd.Series(np.arange(len(frames)), index=frames.frame_id)
    current = pairs[[f"{joint}_t" for joint in JOINTS]].to_numpy(np.float32)
    x = np.column_stack([current, vectors[pairs.frame_id_t.map(by_id)], pairs.delta_t_raw]).astype(np.float32)
    y = pairs[[f"delta_{joint}" for joint in JOINTS]].to_numpy(np.float32)
    return pairs, x, y, current, pairs.next_failure


def make_model(width, task):
    if task == "pose":
        return nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 6))
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(.1),
                         nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6))


def summaries(y, pred, role, failed, posture, task, offset):
    out = []
    groups = [("all", np.ones(len(y), dtype=bool)), ("no_failure_label", ~failed), ("failure_label", failed)]
    for cohort, keep in groups:
        if not keep.any():
            continue
        actual, estimate = y[keep], pred[keep]
        error = np.abs(actual - estimate)
        info = dict(role=role, cohort=cohort, rows=len(error))
        for i, joint in enumerate(["all", *JOINTS]):
            idx = slice(None) if i == 0 else i - 1
            e = error[:, idx]
            out.append(dict(**info, joint=joint, mae=float(e.mean()), rmse=float(np.sqrt(np.square(e).mean())),
                            r2=float(r2_score(actual[:, idx], estimate[:, idx])),
                            p95=float(np.quantile(e, .95)), p99=float(np.quantile(e, .99))))
        if offset is not None:
            actual = actual + offset[keep]
            estimate = estimate + offset[keep]
        def clusters(q):
            z = posture["scaler"].transform(pd.DataFrame(q, columns=JOINTS))
            dtype = posture["kmeans"].cluster_centers_.dtype
            return (posture["kmeans"].predict(z.astype(dtype)),
                    posture["gmm"].predict(posture["pca"].transform(z)[:, :4]))
        observed, derived = clusters(actual), clusters(estimate)
        out[-7].update(kmeans=float((observed[0] == derived[0]).mean()),
                       gmm=float((observed[1] == derived[1]).mean()),
                       endpoint_r2=float(r2_score(actual, estimate)))
    return out


def run(args, task):
    out = args.output / task
    out.mkdir(parents=True, exist_ok=True)
    frame, raw, target, offset, failed = inputs(args.source, task)
    roles = {r: frame.role.eq(r).to_numpy() for r in ("train", "val", "test")}
    x_scaler = StandardScaler().fit(raw[roles["train"]])
    y_scaler = StandardScaler().fit(target[roles["train"]])
    x = {r: torch.from_numpy(x_scaler.transform(raw[m])).cuda() for r, m in roles.items()}
    y = {r: torch.from_numpy(y_scaler.transform(target[m])).cuda() for r, m in roles.items()}
    scale = torch.tensor(y_scaler.scale_, device="cuda", dtype=torch.float32)
    posture = joblib.load(args.source / "pairs/posture_models.joblib")
    joblib.dump((x_scaler, y_scaler), out / "scalers.joblib")
    validation = []
    for name, loss_factory in LOSSES.items():
        for seed in args.seeds:
            dest = out / f"{name}_{seed}"
            dest.mkdir(exist_ok=True)
            marker = dest / "validation.json"
            if marker.exists():
                validation.append(json.loads(marker.read_text()))
                continue
            start = monotonic()
            torch.manual_seed(seed)
            model = make_model(raw.shape[1], task).cuda()
            criterion = loss_factory()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
            amp = torch.amp.GradScaler("cuda")
            best, state, history = float("inf"), None, []
            torch.cuda.reset_peak_memory_stats()
            for epoch in range(args.epochs):
                model.train()
                total = torch.zeros((), device="cuda")
                for batch in torch.randperm(len(x["train"]), device="cuda").split(512):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", torch.float16):
                        loss = criterion(model(x["train"][batch]), y["train"][batch])
                    amp.scale(loss).backward()
                    amp.step(optimizer)
                    amp.update()
                    total += loss.detach() * len(batch)
                model.eval()
                with torch.inference_mode():
                    pred = model(x["val"])
                    val_loss = float(criterion(pred, y["val"]))
                    val_rmse = float(((pred-y["val"])*scale).square().mean().sqrt())
                history.append((epoch+1,float(total)/len(x["train"]),val_loss,val_rmse))
                if val_rmse < best:
                    best, chosen = val_rmse, epoch + 1
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if state is None:
                raise ValueError(f"Nonfinite Validation run {name}/{seed}")
            torch.save(state, dest / "weights.pt")
            pd.DataFrame(history, columns=["epoch","train_objective","val_objective","val_raw_rmse"]).to_csv(
                dest / "curve.csv", index=False)
            row = dict(loss=name, seed=seed, chosen_epoch=chosen, val_rmse=best,
                       seconds=monotonic()-start, cuda_mib=torch.cuda.max_memory_reserved()/2**20)
            marker.write_text(json.dumps(row, indent=2))
            validation.append(row)
            print(task, name, seed, round(best, 5), flush=True)
    score = pd.DataFrame(validation)
    score.to_csv(out / "validation_ranking.csv", index=False)
    choice = score.groupby("loss").val_rmse.mean().idxmin()
    (out / "lock.json").write_text(json.dumps(dict(task=task,selected=choice,criterion="mean Validation raw RMSE",
                                                       epochs=args.epochs,seeds=args.seeds),indent=2))
    metrics = []
    for row in validation:
        dest = out / f"{row['loss']}_{row['seed']}"
        model = make_model(raw.shape[1], task).cuda().eval()
        model.load_state_dict(torch.load(dest / "weights.pt", weights_only=True))
        for role in ("val", "test"):
            with torch.inference_mode():
                pred = y_scaler.inverse_transform(model(x[role]).cpu().numpy())
            mask = roles[role]
            for result in summaries(target[mask], pred, role, failed.to_numpy()[mask], posture, task,
                                    None if offset is None else offset[mask]):
                metrics.append({**row, **result})
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--epochs", type=int, default=16)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42,43])
    args = cli.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    for task in ("pose", "delta"):
        run(args, task)
