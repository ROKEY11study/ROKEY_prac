"""Evaluate the existing six-joint classifiers using video-disjoint cross-validation."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from torch.utils.data import TensorDataset

from pca_practice import save_csv
from softmax_error_diagnostics import configure_plots
from softmax_error_experiment import KNearest, build_model, fit_transforms, predictions, report_metrics, transform_data
from softmax_experiment import BOOTSTRAPS, DeviceBatches, SEEDS, TRAIN, bootstrap_metrics, read_frames, read_manifest
from softmax_regression import cuda_device, train_model

FOLDS = 5
SPLIT_SEED = 42
K = 15
EPOCHS = 30
BATCH = 2048
LR = .001
MODELS = ("Softmax", "MLP", "KNN")
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "failure_recall",
           "failure_precision", "false_alarm_rate")


def split_training(frame, classes):
    groups = frame["video_id"].to_numpy()
    labels = frame["behavior"].to_numpy()
    roles = np.full(len(frame), -1)
    counts = []
    splits = list(StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SPLIT_SEED)
                  .split(frame, labels, groups))
    for fold, (train, validation) in enumerate(splits, 1):
        overlap = len(np.intersect1d(groups[train], groups[validation]))
        if (overlap or (roles[validation] != -1).any() or set(labels[train]) != set(classes)
                or set(labels[validation]) != set(classes)):
            raise ValueError(f"Fold {fold} has group leakage, duplicate validation rows or missing classes.")
        roles[validation] = fold
        for role, rows in (("fit", train), ("validation", validation)):
            part = frame.iloc[rows]
            for name in classes:
                group = part.loc[part["behavior"].eq(name)]
                counts.append(dict(fold=fold, role=role, behavior=name, rows=len(group),
                                   videos=group["video_id"].nunique(), overlapping_video_ids=overlap))
    if (roles < 1).any():
        raise ValueError("Some Training rows have no out-of-fold assignment.")
    return splits, roles, pd.DataFrame(counts)


def score_fold(train, validation, classes, device):
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    nearest = KNearest(train)
    closest = nearest.neighbors(validation[0], K)
    estimate = nearest.vote(closest, len(classes), K)
    yield "KNN", None, estimate, 0., perf_counter()-started, torch.cuda.max_memory_allocated(device)/2**20

    loader = TensorDataset(*train)
    for name in MODELS[:2]:
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = build_model(train[0].shape[1], len(classes), nonlinear=name == "MLP").to(device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            train_model(model, DeviceBatches(loader, BATCH, seed), device, learning_rate=LR,
                        epochs=EPOCHS, verbose=False)
            torch.cuda.synchronize(device)
            training_seconds = perf_counter()-started
            started = perf_counter()
            estimate, _ = predictions(model, validation, binary=False)
            yield (name, seed, estimate, training_seconds, perf_counter()-started,
                   torch.cuda.max_memory_allocated(device)/2**20)


def aggregate(out, individual, oof, y, videos, classes):
    by_fold = individual.groupby(["model", "fold"], as_index=False)[list(METRICS)].mean()
    summary = by_fold.groupby("model")[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    save_csv(by_fold, out, "fold_means.csv")
    save_csv(summary.reset_index(), out, "cv_summary.csv")

    pooled, class_rows, confusions = [], [], []
    for (model, seed), prediction in oof.items():
        if (prediction < 0).any():
            raise ValueError(f"Missing out-of-fold prediction for {model} / {seed}.")
        values, details = report_metrics(model, y, prediction, classes)
        values.update(bootstrap_metrics(y, prediction, videos, len(classes)))
        pooled.append(dict(**values, seed=seed))
        class_rows.append(details.assign(seed=seed))
        matrix = confusion_matrix(y, prediction, labels=np.arange(len(classes)))
        confusions.extend(dict(model=model, seed=seed, actual=label, predicted=guess, count=int(matrix[i, j]))
                          for i, label in enumerate(classes) for j, guess in enumerate(classes))
    save_csv(pd.DataFrame(pooled), out, "oof_summary.csv")
    save_csv(pd.concat(class_rows, ignore_index=True), out, "oof_class_metrics.csv")
    save_csv(pd.DataFrame(confusions), out, "pooled_confusions.csv")

    configure_plots()
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for axis, metric, title in zip(axes, ("macro_f1", "failure_recall"), ("Macro F1", "Failure recall")):
        for model in MODELS:
            values = by_fold.loc[by_fold["model"].eq(model)]
            axis.plot(values["fold"], values[metric], label=model, marker="o")
        axis.set(xlabel="Validation fold", ylabel=title, xticks=range(1, FOLDS+1))
        axis.grid(alpha=.25)
    axes[0].legend()
    figure.savefig(out / "fold_comparison.png", dpi=150)
    plt.close(figure)


def run(eda, out):
    started_at = datetime.now().astimezone()
    started = perf_counter()
    device, driver, gpu = cuda_device()
    manifest = read_manifest(eda)
    frame_path = eda / "training_results/frames.csv"
    frame = read_frames(frame_path, manifest, (TRAIN,))
    classes = sorted(frame["behavior"].unique())
    if len(classes) != 6:
        raise ValueError(f"Expected six behavior classes, found {len(classes)}.")
    splits, roles, counts = split_training(frame, classes)
    oof = {(model, seed): np.full(len(frame), -1) for model in MODELS
           for seed in ((None,) if model == "KNN" else SEEDS)}
    out.mkdir(parents=True, exist_ok=False)
    save_csv(frame[["source_file", "video_id", "behavior"]].assign(fold=roles), out, "split_manifest.csv")
    save_csv(counts, out, "fold_class_support.csv")
    measurements, class_metrics = [], []
    for fold, (fit, held) in enumerate(splits, 1):
        training, validation = frame.iloc[fit], frame.iloc[held]
        transforms = fit_transforms(training, None, ("raw",))
        train, hold = [transform_data(part, transforms, "raw", classes, "behavior", device)
                       for part in (training, validation)]
        truth = hold[1].cpu().numpy()
        for name, seed, guess, fit_seconds, score_seconds, peak_mib in score_fold(train, hold, classes, device):
            oof[name, seed][held] = guess
            result, detail = report_metrics(name, truth, guess, classes)
            measurements.append(dict(**result, fold=fold, seed=seed, validation_rows=len(held),
                                     train_seconds=fit_seconds, score_seconds=score_seconds, peak_cuda_mib=peak_mib))
            class_metrics.append(detail.assign(fold=fold, seed=seed))
            print(f"fold {fold}/{FOLDS} {name} seed={seed} Macro F1={result['macro_f1']:.4f} "
                  f"fit={fit_seconds:.2f}s score={score_seconds:.2f}s", flush=True)
    save_csv(pd.DataFrame(measurements), out, "fold_metrics.csv")
    save_csv(pd.concat(class_metrics, ignore_index=True), out, "fold_class_metrics.csv")
    labels = pd.Index(classes).get_indexer(frame["behavior"])
    aggregate(out, pd.DataFrame(measurements), oof, labels, frame["video_id"].to_numpy(), classes)
    for (name, seed), prediction in oof.items():
        frame[f"{name}_{seed}"] = np.asarray(classes)[prediction]
    keys = ["source_file", "video_id", "behavior", *(f"{name}_{seed}" for name, seed in oof)]
    save_csv(frame[keys].assign(fold=roles), out, "predictions.csv")
    inputs = (frame_path, eda / "model_splits/split_manifest.csv",
              eda / "object_clustering_results/validation_role_manifest.csv")
    metadata = dict(start=started_at.isoformat(), end=datetime.now().astimezone().isoformat(),
                    elapsed_seconds=perf_counter()-started, rows=len(frame), videos=frame["video_id"].nunique(),
                    folds=FOLDS, split_seed=SPLIT_SEED, model_seeds=SEEDS, k=K, epochs=EPOCHS,
                    batch_size=BATCH, learning_rate=LR, classes=classes, bootstrap_replicates=BOOTSTRAPS,
                    data_scope="Existing Training only. External Validation/Test used solely for manifest audit.",
                    gpu=gpu.name, gpu_snapshot=driver, torch=torch.__version__, cuda=torch.version.cuda,
                    scikit_learn=sklearn.__version__, input_sha256={
                        str(path.relative_to(eda)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs
                    })
    (out / "run_summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, args.output)
