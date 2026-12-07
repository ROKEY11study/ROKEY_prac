"""Validate the legacy KNN operating points and run two controlled feature or voting comparisons."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

import behavior_group_cv as cv
from behavior_failure_analysis import classification_rows, load_data
from behavior_failure_benchmark import locked_config
from behavior_failure_nested import rank, threshold_rows, training_partitions, write_scores
from behavior_failure_optimize import InnerPredictions, retrieve_outer_fit_scores
from pca_practice import save_csv
from softmax_error_experiment import KNearest, fit_transforms, transform_data
from softmax_regression import cuda_device


WEIGHTS = (
    (1/3, 1/3, 1/3), (.50, .25, .25), (.25, .50, .25), (.25, .25, .50),
    (.45, .45, .10), (.65, .25, .10), (.25, .65, .10), (.1, .75, .15),
)


def legacy_knn(frame, fit, planned, classes, device):
    scores = np.empty((len(fit), len(classes)), dtype=np.float32)
    for split in range(3):
        mask = planned == split
        a, b = frame.iloc[fit[~mask]], frame.iloc[fit[mask]]
        mapper = fit_transforms(a, None, ("raw",))
        train, held = (transform_data(x, mapper, "raw", classes, "behavior", device) for x in (a, b))
        neighbors = KNearest(train).neighbors(held[0], cv.K)
        scores[mask] = F.one_hot(neighbors, len(classes)).float().mean(dim=1).cpu().numpy()
    return scores


def weighted_voting(context, folder, fold, y, classes, chosen):
    knn = chosen["Optuna_KNN_F1"]
    tree = chosen["Optuna_Boosting_F1"]
    inner_mlp, _ = retrieve_outer_fit_scores(
        folder, "extended", fold, "MLP_none", context.fit, context.planned, classes
    )
    inputs = (
        context.oof(knn["family"], knn["parameters"], knn["feature"]),
        context.oof(tree["family"], tree["parameters"], tree["feature"]),
        inner_mlp,
    )
    measured = []
    for weight in WEIGHTS:
        score = sum(a*p for a, p in zip(weight, inputs))
        measured.append((*rank(y, score, classes), weight))
    winner = max(measured, key=lambda row: row[:2])
    save_csv(pd.DataFrame([
        dict(knn=w[0], boosting=w[1], mlp=w[2], inner_macro_f1=f1,
             inner_transfer_ap=ap, selected=w==winner[2])
        for f1, ap, w in measured
    ]), folder, f"weighted_voting_o{fold}_weights.csv")
    with np.load(folder / f"optimize_o{fold}_evaluation.npz") as saved:
        held = (saved["Optuna_KNN_F1"], saved["Optuna_Boosting_F1"], saved["MLP_base"])
    return tuple(sum(a*p for a, p in zip(winner[2], values)) for values in (inputs, held))


def run(folder):
    start = time.perf_counter()
    frame, classes = load_data()
    labels = pd.Index(classes).get_indexer(frame["behavior"])
    device, _, _ = cuda_device()
    metrics = []
    all_thresholds = []
    for fold in range(1, 6):
        fit, held, planned = training_partitions(frame, fold, folder)
        context = InnerPredictions(frame, labels, fit, held, planned, classes, device)
        chosen = json.loads((folder / f"outer{fold}_chosen.json").read_text())
        data = {
            "LightGBM_F6_joint": (context.oof("LightGBM", {}, "F6_joint"),
                                  context.predict("outer", "LightGBM", {}, "F6_joint")),
        }
        if chosen["ensemble_diagnostics"]["eligible"]:
            data["Ensemble_weighted"] = weighted_voting(context, folder, fold, labels[fit], classes, chosen)
        for name, (inner_p, held_p) in data.items():
            stat, _, _ = classification_rows(labels[held], held_p.argmax(1), classes)
            metrics.append(dict(model=name, fold=fold, **stat, transfer_ap=rank(labels[held], held_p, classes)[1]))
        with np.load(folder / f"baseline_fold_{fold}.npz") as saved:
            data["Baseline_KNN"] = legacy_knn(frame, fit, planned, classes, device), saved["KNN"].copy()
        for name, (inner_p, held_p) in data.items():
            all_thresholds.extend(threshold_rows(fold, name, labels[held], held_p, labels[fit], inner_p, classes))
        write_scores(folder / f"supplement_o{fold}_evaluation.npz", [],
                     **{name: q for name, (_, q) in data.items()})
        print(f"Supplement fold {fold} completed", flush=True)
    save_csv(pd.DataFrame(metrics), folder, "supplement_metrics.csv")
    save_csv(pd.DataFrame(all_thresholds), folder, "supplement_thresholds.csv")
    print(f"Supplements completed in {time.perf_counter()-start:.1f}s", flush=True)


def seed_sensitivity(folder, seed):
    """Keep each selected recipe fixed and recalibrate its alarm inside the same groups."""
    frame, classes = load_data()
    labels = pd.Index(classes).get_indexer(frame["behavior"])
    device, _, _ = cuda_device()
    originals = pd.read_csv(folder/"guarded_metrics.csv")
    original_thresholds = pd.read_csv(folder/"guarded_thresholds.csv")
    summary, evaluated_thresholds = [], []
    for fold in range(1, 6):
        fit, held, planned = training_partitions(frame, fold, folder)
        context = InnerPredictions(frame, labels, fit, held, planned, classes, device, seed=seed)
        choices = json.loads((folder/f"guarded_o{fold}_chosen.json").read_text())
        for policy, choice in choices.items():
            family, feature, options = locked_config(choice)
            start = time.perf_counter()
            inner_score = context.oof(family, options, feature=feature)
            held_score = context.predict("outer", family, options, feature=feature)
            values, _, _ = classification_rows(labels[held], held_score.argmax(1), classes)
            baseline = originals.loc[originals["fold"].eq(fold) & originals["model"].eq(policy)].iloc[0]
            summary.append(dict(model=policy, recipe=choice["model"], fold=fold, seed=seed, **values,
                                transfer_ap=rank(labels[held], held_score, classes)[1],
                                macro_f1_seed42=baseline["macro_f1"], transfer_ap_seed42=baseline["transfer_ap"],
                                seconds=time.perf_counter()-start))
            old = original_thresholds.loc[original_thresholds["fold"].eq(fold)
                                          & original_thresholds["model"].eq(policy)]
            thresholds = pd.DataFrame(threshold_rows(fold, policy, labels[held], held_score, labels[fit],
                                                     inner_score, classes))
            evaluated_thresholds.extend(thresholds.merge(
                old[["target_fpr", "scope", "tp", "fp"]].rename(columns={"tp":"tp_seed42", "fp":"fp_seed42"}),
                on=["target_fpr", "scope"], validate="1:1",
            ).assign(seed=seed).to_dict("records"))
        print(f"Seed {seed} completed fold {fold}", flush=True)
    save_csv(pd.DataFrame(summary), folder, "seed_sensitivity.csv")
    save_csv(pd.DataFrame(evaluated_thresholds), folder, "seed_sensitivity_thresholds.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-check", type=int)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.seed_check is None:
            run(args.output)
        else:
            seed_sensitivity(args.output, args.seed_check)
