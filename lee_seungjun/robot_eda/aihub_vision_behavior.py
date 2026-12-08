"""Compare paired RobotArm vision and joint features on frozen role assignments."""

import argparse
import json
from pathlib import Path
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

JOINTS = [f"j{i}" for i in range(1, 7)]
FEATURES = [f"resnet{depth}_{view}" for depth in (18, 50) for view in ("full", "roi")]
BASE = dict(width=128, layers=2, activation="relu", dropout=0., norm=False,
            regularization="none", decay=0., loss="ce", weighted=False, lr=.001,
            scheduler=False)


def load_cache(frame, cache):
    arrays = {name: [] for name in FEATURES}
    identities = []
    detected = []
    for path in sorted(cache.glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            identities.append(payload["frame_id"])
            detected.append(payload["roi_detected"])
            for name in FEATURES:
                arrays[name].append(payload[name])
    if not identities or not np.array_equal(np.concatenate(identities),
                                             frame["frame_id"].to_numpy(dtype=str)):
        raise ValueError(f"Incorrect or incomplete feature cache: {cache}")
    values = {name: np.concatenate(shards) for name, shards in arrays.items()}
    if not all(np.isfinite(array).all() for array in values.values()):
        raise ValueError("Non-finite embeddings")
    values["roi_detected"] = np.concatenate(detected).astype(np.float32)
    return values


def raw_input(frame, features, name):
    if name in ("knn", "joints"):
        return frame[JOINTS].to_numpy(dtype=np.float32)
    fusion = name.startswith("fusion_")
    key = name.removeprefix("fusion_")
    parts = [features[key]]
    if key.endswith("_roi"):
        parts.append(features["roi_detected"][:, None])
    if fusion:
        parts.insert(0, frame[JOINTS].to_numpy(dtype=np.float32))
    return np.concatenate(parts, axis=1, dtype=np.float32)


def model_for(width, classes, config):
    input_dim = width
    steps = []
    for hidden in config.get("widths", [config["width"]] * config["layers"]):
        steps.append(nn.Linear(input_dim, hidden))
        if config["norm"]:
            steps.append(nn.BatchNorm1d(hidden))
        steps.append(nn.ReLU() if config["activation"] == "relu" else nn.GELU())
        if config["dropout"]:
            steps.append(nn.Dropout(config["dropout"]))
        input_dim = hidden
    return nn.Sequential(*steps, nn.Linear(input_dim, classes))


def loss_for(logits, labels, weights, config):
    log_prob = F.log_softmax(logits.float(), dim=1).gather(1, labels[:, None]).flatten()
    loss = -log_prob
    if config["loss"] == "focal":
        loss = loss * (1 - log_prob.exp()).square()
    return (loss * weights[labels]).mean() if config["weighted"] else loss.mean()


@torch.no_grad()
def predict(model, inputs, labels, config, weights):
    model.eval()
    predictions = []
    total_loss = 0.
    for x, y in zip(inputs.split(2048), labels.split(2048)):
        with torch.autocast("cuda", torch.float16):
            logits = model(x)
        total_loss += float(loss_for(logits, y, weights, config)) * len(y)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions), total_loss / len(labels)


def fit(inputs, targets, cfg, classes, epochs, seed, trial=None):
    start = monotonic()
    torch.manual_seed(seed)
    model = model_for(inputs[0].shape[1], classes, cfg).cuda()
    decay = cfg["decay"] if cfg["regularization"] == "adamw" else 0.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=decay)
    schedule = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1)
                if cfg["scheduler"] else None)
    amp = torch.amp.GradScaler("cuda")
    counts = torch.bincount(targets[0], minlength=classes)
    weights = (len(targets[0]) / (classes * counts)).float()
    best_score, best_state, best_epoch = -1., None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if cfg.get("oversample", False):
            order = torch.multinomial(weights[targets[0]], len(inputs[0]), replacement=True)
        else:
            order = torch.randperm(len(inputs[0]), device="cuda")
        for index in order.split(512):
            if len(index) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                logits = model(inputs[0][index])
                loss = loss_for(logits, targets[0][index], weights, cfg)
                if cfg["regularization"] == "l2":
                    loss += .5 * cfg["decay"] * sum(p.square().sum() for p in model.parameters()
                                                    if p.ndim > 1)
                if cfg["regularization"] == "l1":
                    loss += cfg["decay"] * sum(p.abs().sum() for p in model.parameters() if p.ndim > 1)
            amp.scale(loss).backward()
            amp.step(optimizer)
            amp.update()
        train_pred, train_loss = predict(model, inputs[0], targets[0], cfg, weights)
        val_pred, val_loss = predict(model, inputs[1], targets[1], cfg, weights)
        if not np.isfinite([train_loss, val_loss]).all():
            raise FloatingPointError("Nonfinite classification loss")
        training = f1_score(targets[0].cpu().numpy(), train_pred, average="macro")
        score = f1_score(targets[1].cpu().numpy(), val_pred, average="macro")
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            train_macro_f1=training, val_macro_f1=score,
                            lr=optimizer.param_groups[0]["lr"], seconds=monotonic() - start))
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: param.detach().cpu().clone()
                          for key, param in model.state_dict().items()}
        if schedule:
            schedule.step(score)
        if trial:
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(best_state)
    pred, _ = predict(model, inputs[1], targets[1], cfg, weights)
    return best_state, pred, history, best_epoch


def classification(y, p, labels, output, prefix, frames=None):
    precision, recall, macro, _ = precision_recall_fscore_support(
        y, p, average="macro", zero_division=0)
    values = {"accuracy": accuracy_score(y, p), "macro_precision": precision,
              "macro_recall": recall, "macro_f1": macro, "weighted_f1": f1_score(
                  y, p, average="weighted", zero_division=0)}
    report = classification_report(y, p, labels=np.arange(len(labels)), target_names=labels,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(output / f"{prefix}_classes.csv")
    matrix = confusion_matrix(y, p, labels=np.arange(len(labels)))
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(output / f"{prefix}_confusion.csv")
    if frames is not None:
        frames[["frame_id", "video_id"]].assign(
            truth=np.asarray(labels)[y], prediction=np.asarray(labels)[p]
        ).to_parquet(output / f"{prefix}_predictions.parquet", index=False)
    return values


def suggest(trial):
    regularization = trial.suggest_categorical("regularization", ["none", "l2", "adamw"])
    return dict(
        width=trial.suggest_categorical("width", [128, 256, 512]),
        layers=trial.suggest_int("layers", 1, 3),
        activation=trial.suggest_categorical("activation", ["relu", "gelu"]),
        dropout=trial.suggest_categorical("dropout", [0., .15, .3]),
        norm=trial.suggest_categorical("norm", [False, True]),
        regularization=regularization,
        decay=trial.suggest_float("decay", 1e-6, 1e-2, log=True) if regularization != "none" else 0.,
        loss=trial.suggest_categorical("loss", ["ce", "focal"]),
        weighted=trial.suggest_categorical("weighted", [False, True]),
        scheduler=trial.suggest_categorical("scheduler", [False, True]),
        lr=trial.suggest_float("lr", 2e-4, 3e-3, log=True),
    )


def gpu_inputs(raw, train, val):
    scaler = StandardScaler().fit(raw[train])
    scaled = [scaler.transform(raw[rows]) for rows in (train, val)]
    return tuple(torch.as_tensor(x, device="cuda") for x in scaled), scaler


def save_run(output, name, labels, scaler, config, state, pred, history, epoch, seed, yval, val):
    output.mkdir()
    torch.save(state, output / "weights.pt")
    np.savez(output / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
    (output / "model.json").write_text(json.dumps(
        dict(input=name, classes=labels, config=config, seed=seed, selected_epoch=epoch),
        ensure_ascii=False, indent=2) + "\n")
    series = pd.DataFrame(history)
    series.to_csv(output / "learning.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, metric in zip(axes, ("loss", "macro_f1")):
        for role in ("train", "val"):
            axis.plot(series.epoch, series[f"{role}_{metric}"], label=role)
        axis.axvline(epoch, color="grey", linestyle=":")
        axis.set(xlabel="Epoch", ylabel=metric)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "learning.png")
    plt.close(figure)
    return classification(yval, pred, labels, output, "val", val)


def train(args, frame):
    frame = frame[frame["role"].isin(["train", "val"])].reset_index(drop=True)
    features = load_cache(frame, args.features)
    train_rows = frame["role"].eq("train").to_numpy()
    val_rows = frame["role"].eq("val").to_numpy()
    labels = sorted(frame.loc[train_rows, "behavior"].unique().tolist())
    y = np.array([labels.index(label) for label in frame["behavior"]], dtype=np.int64)
    targets = [torch.as_tensor(y[role], device="cuda") for role in (train_rows, val_rows)]
    yval = y[val_rows]
    val = frame[val_rows]
    args.output.mkdir(parents=True, exist_ok=False)
    stats = []
    start = monotonic()
    raw = raw_input(frame, features, "knn")
    scaler = StandardScaler().fit(raw[train_rows])
    x_train, x_val = [scaler.transform(raw[role]) for role in (train_rows, val_rows)]
    count = len(labels)
    # Keep the existing exact-distance KNN approach and choose k using Validation.
    _, neighbors = cKDTree(x_train).query(x_val, k=25, workers=6)
    ranked = []
    for k in (1, 3, 5, 9, 15, 25):
        votes = (y[train_rows][neighbors[:, :k]][:, :, None] == np.arange(count)).sum(axis=1)
        pred = votes.argmax(axis=1)
        ranked.append((f1_score(yval, pred, average="macro"), k, pred))
    _, k, pred = max(ranked, key=lambda row: (row[0], -row[1]))
    knn = args.output / "knn"
    knn.mkdir()
    np.savez(knn / "weights.npz", x=x_train, y=y[train_rows], mean=scaler.mean_, scale=scaler.scale_)
    (knn / "model.json").write_text(json.dumps(dict(input="knn", classes=labels, k=k),
                                              ensure_ascii=False, indent=2) + "\n")
    stats.append(dict(model="knn", seed=42, seconds=monotonic() - start,
                      **classification(yval, pred, labels, knn, "val", val)))
    for name in ["joints", *FEATURES, *(f"fusion_{key}" for key in FEATURES)]:
        for seed in args.seeds:
            tic = monotonic()
            torch.cuda.reset_peak_memory_stats()
            inputs, scaler = gpu_inputs(raw_input(frame, features, name), train_rows, val_rows)
            fitted = fit(inputs, targets, BASE, count, args.epochs, seed)
            state, pred, history, epoch = fitted
            target = args.output / f"{name}_{seed}"
            metrics = save_run(target, name, labels, scaler, BASE, *fitted, seed, yval, val)
            stats.append(dict(model=name, seed=seed, seconds=monotonic() - tic,
                              peak_cuda_mib=torch.cuda.max_memory_reserved() / 2**20,
                              selected_epoch=epoch, train_macro_f1=history[epoch - 1]["train_macro_f1"],
                              **metrics))
            print(name, seed, metrics, flush=True)
            pd.DataFrame(stats).to_csv(args.output / "validation.csv", index=False)
            del inputs
    if args.trials:
        scores = pd.DataFrame(stats).groupby("model")["macro_f1"].mean()
        name = scores[scores.index.str.startswith("fusion_")].idxmax()
        inputs, scaler = gpu_inputs(raw_input(frame, features, name), train_rows, val_rows)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=3,
                                                                       n_warmup_steps=3))
        def objective(trial):
            cfg = suggest(trial)
            _, p, _, _ = fit(inputs, targets, cfg, count, args.epochs, 42, trial)
            return f1_score(yval, p, average="macro")
        for activation, reg, loss, weighted, norm in [
            ("relu", "none", "ce", False, False),
            ("gelu", "adamw", "ce", True, True),
            ("relu", "l2", "focal", True, True),
            ("gelu", "adamw", "focal", False, False),
        ][:args.trials]:
            study.enqueue_trial(dict(width=256, layers=2, activation=activation, regularization=reg,
                                     loss=loss, weighted=weighted, norm=norm, dropout=.15,
                                     scheduler=True, lr=.001, **({"decay": .001} if reg != "none" else {})))
        study.optimize(objective, n_trials=args.trials, timeout=args.hpo_seconds)
        study.trials_dataframe().to_csv(args.output / "optuna_trials.csv", index=False)
        cfg = {**BASE, **study.best_params}
        for seed in args.seeds:
            tic = monotonic()
            torch.cuda.reset_peak_memory_stats()
            fitted = fit(inputs, targets, cfg, count, args.epochs, seed)
            target = args.output / f"optimized_{seed}"
            metrics = save_run(target, name, labels, scaler, cfg, *fitted, seed, yval, val)
            stats.append(dict(model="optimized", input=name, seed=seed, seconds=monotonic() - tic,
                              peak_cuda_mib=torch.cuda.max_memory_reserved() / 2**20,
                              selected_epoch=fitted[-1],
                              train_macro_f1=fitted[2][fitted[-1] - 1]["train_macro_f1"], **metrics))
        # Use the selected fusion recipe for a controlled activation comparison.
        for activation in ("relu", "gelu"):
            seed = args.seeds[0]
            if activation == cfg["activation"]:
                continue
            tic = monotonic()
            altered = {**cfg, "activation": activation}
            torch.cuda.reset_peak_memory_stats()
            fitted = fit(inputs, targets, altered, count, args.epochs, seed)
            control = f"activation_{activation}"
            metrics = save_run(args.output / f"{control}_{seed}", name, labels, scaler,
                               altered, *fitted, seed, yval, val)
            stats.append(dict(model=control, input=name, seed=seed, seconds=monotonic() - tic,
                              peak_cuda_mib=torch.cuda.max_memory_reserved() / 2**20,
                              selected_epoch=fitted[-1],
                              train_macro_f1=fitted[2][fitted[-1] - 1]["train_macro_f1"], **metrics))
    pd.DataFrame(stats).to_csv(args.output / "validation.csv", index=False)
    feature_config = json.loads((args.features / "configuration.json").read_text())
    (args.output / "locked.json").write_text(json.dumps(
        dict(models=sorted(d.name for d in args.output.iterdir() if (d / "model.json").exists()),
             train=int(train_rows.sum()), val=int(val_rows.sum()), seconds=monotonic() - start,
             seed=args.seeds, epochs=args.epochs, trials=args.trials,
             features=feature_config), indent=2) + "\n")


def paired_interval(y, a, b, groups, classes):
    _, inverse = np.unique(groups, return_inverse=True)
    matrices = np.zeros((inverse.max() + 1, 2, classes, classes), dtype=np.int32)
    for i, prediction in enumerate((a, b)):
        np.add.at(matrices[:, i], (inverse, y, prediction), 1)

    def delta(confusion):
        denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
        diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
        score = np.divide(2 * diagonal, denominator, out=np.zeros_like(denominator, dtype=float),
                          where=denominator > 0).mean(axis=-1)
        return score[0] - score[1]

    rng = np.random.default_rng(42)
    groups = len(matrices)
    draws = [delta(matrices[rng.integers(groups, size=groups)].sum(axis=0)) for _ in range(1000)]
    return {"macro_f1_difference": delta(matrices.sum(axis=0)),
            "interval_95": np.quantile(draws, [.025, .975]).tolist(),
            "unit": "video_id", "bootstrap_repetitions": len(draws)}


def evaluate(args, frame):
    seen_postures = pd.MultiIndex.from_frame(frame.loc[frame["role"].ne("test"), JOINTS])
    frame = frame[frame["role"].eq("test")].reset_index(drop=True)
    seen = pd.MultiIndex.from_frame(frame[JOINTS]).isin(seen_postures)
    features = load_cache(frame, args.features)
    spec = json.loads((args.frozen / "locked.json").read_text())
    test_config = json.loads((args.features / "configuration.json").read_text())
    fit_config = spec["features"]
    for key in fit_config.keys() | test_config.keys():
        if key not in {"roles", "shard"} and fit_config.get(key) != test_config.get(key):
            raise ValueError(f"Frozen feature configuration changed for Test: {key}")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    predictions = {}
    for key in spec["models"]:
        saved = args.frozen / key
        model_spec = json.loads((saved / "model.json").read_text())
        name, labels = model_spec["input"], model_spec["classes"]
        y = np.array([labels.index(label) for label in frame["behavior"]])
        raw = raw_input(frame, features, name)
        if name == "knn":
            with np.load(saved / "weights.npz") as weights:
                x = ((raw - weights["mean"]) / weights["scale"]).astype(np.float32)
                k = model_spec["k"]
                _, ids = cKDTree(weights["x"]).query(x, k=list(range(1, k + 1)), workers=6)
                pred = (weights["y"][ids, None] == np.arange(len(labels))).sum(axis=1).argmax(1)
        else:
            with np.load(saved / "scaler.npz") as scaler:
                x = ((raw - scaler["mean"]) / scaler["scale"]).astype(np.float32)
            model = model_for(raw.shape[1], len(labels), model_spec["config"]).cuda()
            model.load_state_dict(torch.load(saved / "weights.pt", weights_only=True))
            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", torch.float16):
                pred = np.concatenate([model(t).argmax(dim=1).cpu().numpy()
                                       for t in torch.as_tensor(x, device="cuda").split(2048)])
        output = args.output / key
        output.mkdir()
        metrics = classification(y, pred, labels, output, "test", frame)
        rows.append(dict(model=key, **metrics, unseen_pose_rows=int((~seen).sum()),
                         unseen_pose_macro_f1=f1_score(y[~seen], pred[~seen], average="macro")))
        predictions[key] = pred
    pd.DataFrame(rows).to_csv(args.output / "historical_test.csv", index=False)
    validation = pd.read_csv(args.frozen / "validation.csv")
    candidates = validation[validation["model"].ne("knn") &
                            ~validation["model"].str.startswith("activation_")]
    selected = candidates.groupby("model")["macro_f1"].mean().idxmax()
    seed = int(candidates.loc[candidates["model"].eq(selected), "seed"].min())
    key = f"{selected}_{seed}"
    interval = paired_interval(y, predictions[key], predictions["knn"], frame["video_id"], len(labels))
    interval.update(candidate=key, baseline="knn", scope="historical_test_only")
    (args.output / "paired_bootstrap.json").write_text(json.dumps(interval, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "features", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--hpo-seconds", type=int, default=900)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    data = pd.read_parquet(args.manifest)
    if args.frozen:
        evaluate(args, data)
    else:
        train(args, data)
