"""Nested video-group screening and locked failure thresholds."""

import argparse
import json
import pickle
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import (
    FPR_LIMITS, GRASP_FAILURE, TRANSFER, TRANSFER_FAILURE, classification_rows, load_data,
)
from behavior_failure_models import DISTANCES, KS, TREES, VOTES, FeatureMap, NeighborModel, fit_and_score
from pca_practice import save_csv
from softmax_regression import cuda_device

SEED = 42


def write_scores(file, rows, **scores):
    temp = file.with_suffix(".tmp.npz")
    np.savez_compressed(temp, _log=json.dumps(rows), **scores)
    temp.replace(file)


def read_scores(file):
    with np.load(file) as arrays:
        return json.loads(arrays["_log"].item()), {k: arrays[k] for k in arrays.files if not k.startswith("_")}


def training_partitions(frame, outer, folder):
    file = folder / f"inner_folds_outer{outer}.npz"
    fit = np.flatnonzero(frame["fold"].ne(outer))
    held = np.flatnonzero(frame["fold"].eq(outer))
    if file.exists():
        with np.load(file) as saved:
            planned = saved["validation_fold"]
    else:
        data = frame.iloc[fit]
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        planned = np.full(len(fit), -1)
        for number, (_, val) in enumerate(splitter.split(data, data["behavior"], data["video_id"])):
            planned[val] = number
        np.savez_compressed(file, validation_fold=planned)
    if set(planned.tolist()) != {0, 1, 2}:
        raise ValueError("Invalid inner fold manifest.")
    check = frame.iloc[fit][["video_id"]].assign(inner=planned)
    if check.groupby("video_id")["inner"].nunique().max() != 1:
        raise ValueError("Video crosses inner training and validation.")
    return fit, held, planned


def timed_fit(call):
    process = psutil.Process()
    done = Event()
    peak = process.memory_info().rss
    initial = peak

    def track():
        nonlocal peak
        while not done.wait(.025):
            peak = max(peak, process.memory_info().rss)

    sampler = Thread(target=track, daemon=True)
    sampler.start()
    try:
        scores, model, metrics = call()
        model_size = (sum(v.numel()*v.element_size() for v in model.parameters())
                      if isinstance(model, torch.nn.Module) else len(pickle.dumps(model, protocol=5)))
        metrics.update(model_bytes=model_size, ram_peak_mib=peak/2**20, ram_added_peak_mib=(peak-initial)/2**20)
        return scores, metrics
    finally:
        done.set()
        sampler.join()


def screen(frame, y, fit, held, device, target_path, families=None):
    if target_path.exists():
        return read_scores(target_path)
    xfit, xheld = frame.iloc[fit], frame.iloc[held]
    mapper = FeatureMap(xfit).fit(xfit, "F0", device)
    x, q = mapper.transform(xfit), mapper.transform(xheld)
    bank = {}
    measurements = []
    for metric in DISTANCES:
        stamp = time.perf_counter()
        neighbor = NeighborModel(x, y[fit], metric)
        built = time.perf_counter()
        cache = neighbor.query(q, max(KS))
        elapsed = time.perf_counter()-built
        candidates = [(k, "uniform", "none") for k in (KS if metric == "euclidean" else (15,))]
        if metric == "euclidean":
            candidates.extend((15, vote, "none") for vote in VOTES[1:])
            candidates.extend((15, "uniform", balance) for balance in ("inverse_frequency", "rare_sqrt", "local_density"))
        for k, vote, balance in candidates:
            name = f"KNN_{metric}_{vote}_k{k}"
            if balance != "none":
                name += f"_{balance}"
            begin = time.perf_counter()
            bank[name] = neighbor.vote(cache, k, vote, balance)
            measurements.append(dict(
                model=name, fit_seconds=built-stamp, score_seconds=elapsed+time.perf_counter()-begin,
                covariance_condition=neighbor.condition, cached_neighbors=max(KS),
                model_bytes=neighbor.x.nbytes+neighbor.y.nbytes,
            ))
    for name in families or TREES:
        bank[name], metrics = timed_fit(lambda: fit_and_score(name, x, y[fit], q, device))
        measurements.append(dict(model=name, **metrics))
        print(f"{target_path.stem} {name} fit {metrics['fit_seconds']:.1f}s", flush=True)
    write_scores(target_path, measurements, **bank)
    return measurements, bank


def rank(y, scores, classes):
    target = classes.index(TRANSFER_FAILURE)
    is_failure = y == target
    return (
        f1_score(y, scores.argmax(axis=1), labels=np.arange(len(classes)), average="macro", zero_division=0),
        average_precision_score(is_failure, scores[:, target]),
    )


def score_scope(y, p, classes, scope):
    i = classes.index(TRANSFER_FAILURE)
    j = classes.index(TRANSFER)
    g = classes.index(GRASP_FAILURE)
    if scope == "transfer_vs_transfer":
        positive, negative = y == i, y == j
        score = np.divide(p[:, i], p[:, i]+p[:, j], out=np.zeros(len(y)), where=(p[:, i]+p[:, j])>0.)
    elif scope == "transfer_vs_nonfailure":
        positive, negative, score = y == i, ~np.isin(y, (i, g)), p[:, i]
    elif scope == "any_failure":
        positive, negative, score = np.isin(y, (i, g)), ~np.isin(y, (i, g)), p[:, i]+p[:, g]
    else:
        raise ValueError(scope)
    return positive, negative, score


def cutoff(scores, max_fpr):
    budget = min(int(len(scores)*max_fpr), len(scores)-1)
    if budget < 0:
        raise ValueError("Threshold calibration requires negative training examples.")
    # Strict > keeps all ties at the boundary below the requested calibration FPR.
    return float(np.partition(scores, len(scores)-1-budget)[-1-budget])


def threshold_rows(fold, name, y, score, inner_y, inner, classes):
    rows = []
    for scope in ("transfer_vs_transfer", "transfer_vs_nonfailure", "any_failure"):
        ip, inn, p = score_scope(inner_y, inner, classes, scope)
        pos, neg, q = score_scope(y, score, classes, scope)
        for fpr in FPR_LIMITS:
            threshold = cutoff(p[inn], fpr)
            alarm = q > threshold
            tp, fp = int((alarm & pos).sum()), int((alarm & neg).sum())
            rows.append(dict(model=name, fold=fold, scope=scope, target_fpr=fpr, threshold=threshold,
                             inner_fpr=float((p[inn] > threshold).mean()),
                             inner_recall=float((p[ip] > threshold).mean()), positives=int(pos.sum()),
                             negatives=int(neg.sum()), tp=tp, fp=fp, recall=tp/pos.sum(), fpr=fp/neg.sum(),
                             precision=tp/max(1, tp+fp)))
    return rows


def baseline_array(folder, fold, name="KNN"):
    with np.load(folder / f"baseline_fold_{fold}.npz") as file:
        return file[name].copy()


def screen_outer(frame, y, classes, device, folder, outer):
    fit, held, planned = training_partitions(frame, outer, folder)
    inner = {}
    rows = []
    for number in range(3):
        part = planned == number
        costs, scores = screen(frame, y, fit[~part], fit[part], device, folder / f"screen_o{outer}_i{number+1}.npz")
        rows.extend(dict(**row, fold=outer, inner_fold=number+1, level="inner") for row in costs)
        for key, p in scores.items():
            inner.setdefault(key, np.zeros((len(fit), len(classes)), np.float32))[part] = p
    inner_ranks = {name: rank(y[fit], scores, classes) for name, scores in inner.items()}
    ranking = [dict(model=name, inner_macro_f1=pair[0], inner_transfer_ap=pair[1])
               for name, pair in sorted(inner_ranks.items(), key=lambda x: x[1], reverse=True)]
    save_csv(pd.DataFrame(ranking), folder, f"inner_model_selection_o{outer}.csv")
    selected = max(inner_ranks, key=inner_ranks.get)
    selected_ap = max(inner_ranks, key=lambda name: inner_ranks[name][1])
    costs, outer_scores = screen(frame, y, fit, held, device, folder / f"screen_o{outer}_fixed.npz")
    rows.extend(dict(**row, fold=outer, inner_fold=None, level="outer") for row in costs)
    outer_scores.update(Baseline_KNN=baseline_array(folder, outer),
                        Nested_screen_F1=outer_scores[selected],
                        Nested_screen_AP=outer_scores[selected_ap])
    inner.update(Nested_screen_F1=inner[selected], Nested_screen_AP=inner[selected_ap])
    metrics, classes_result, cutoffs = [], [], []
    for name, score in outer_scores.items():
        row, detail, _ = classification_rows(y[held], score.argmax(axis=1), classes)
        metrics.append(dict(model=name, fold=outer, **row,
                            transfer_ap=rank(y[held], score, classes)[1]))
        classes_result.extend(detail.assign(model=name, fold=outer).to_dict("records"))
        if name in inner:
            cutoffs.extend(threshold_rows(outer, name, y[held], score, y[fit], inner[name], classes))
    scores_file = folder / f"screen_o{outer}_evaluation.npz"
    write_scores(scores_file, [], **outer_scores)
    for key, values in (("metrics", metrics), ("classes", classes_result), ("thresholds", cutoffs), ("resources", rows)):
        save_csv(pd.DataFrame(values), folder, f"screen_o{outer}_{key}.csv")
    print(f"Outer {outer} locked selections F1={selected} AP={selected_ap}", flush=True)


def aggregate(folder, stage):
    for key in ("metrics", "classes", "thresholds", "resources"):
        paths = sorted(folder.glob(f"{stage}_o*_{key}.csv"))
        if paths:
            raw = pd.concat([pd.read_csv(file) for file in paths], ignore_index=True)
            save_csv(raw, folder, f"{stage}_{key}.csv")
            if key == "metrics":
                numeric = raw.drop(columns="fold").groupby("model").mean(numeric_only=True)
                numeric["macro_f1_std"] = raw.groupby("model")["macro_f1"].std()
                save_csv(numeric.sort_values("macro_f1", ascending=False).reset_index(),
                         folder, f"{stage}_comparison.csv")


def run(folder, folds):
    started = time.perf_counter()
    frame, classes = load_data()
    y = pd.Index(classes).get_indexer(frame["behavior"])
    device, _, _ = cuda_device()
    for outer in folds:
        if not (folder / f"screen_o{outer}_metrics.csv").exists():
            screen_outer(frame, y, classes, device, folder, outer)
        aggregate(folder, "screen")
    print(f"Screening finished in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output, args.folds)
