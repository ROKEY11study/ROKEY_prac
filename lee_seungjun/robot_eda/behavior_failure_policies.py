"""Apply predeclared operating constraints to the checkpointed nested comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import GRASP_FAILURE, TRANSFER_FAILURE, classification_rows, load_data
from behavior_failure_nested import aggregate, cutoff, rank, score_scope, threshold_rows, training_partitions, write_scores
from behavior_failure_optimize import retrieve_outer_fit_scores
from pca_practice import save_csv

CLASSIFIER_FPR = .04
CLASSIFIER_PRECISION = .65
TRANSFER_FPR = .01


def argmax_failure(y, p, classes):
    failures = [classes.index(label) for label in (GRASP_FAILURE, TRANSFER_FAILURE)]
    pos, pred = np.isin(y, failures), np.isin(p.argmax(1), failures)
    return (float((pred & ~pos).sum()/(~pos).sum()),
            float((pred & pos).sum()/max(1, pred.sum())))


def choose(folder, frame, all_y, classes, outer):
    fit, held, planned = training_partitions(frame, outer, folder)
    y = all_y[fit]
    trace = []
    choices = {}
    for stage, rank_prefix in (("screen", "inner_model_selection"), ("extended", "extended_inner_model_selection")):
        for row in pd.read_csv(folder / f"{rank_prefix}_o{outer}.csv").itertuples():
            name = row.model
            if "F7" in name:
                continue
            p, _ = retrieve_outer_fit_scores(folder, stage, outer, name, fit, planned, classes)
            fpr, precision = argmax_failure(y, p, classes)
            pos, neg, score = score_scope(y, p, classes, "transfer_vs_nonfailure")
            alarm = score > cutoff(score[neg], TRANSFER_FPR)
            recall = float(alarm[pos].mean())
            trace.append(dict(model=name, source=stage, inner_f1=row.inner_macro_f1, inner_ap=row.inner_transfer_ap,
                              classifier_fpr=fpr, classifier_precision=precision, transfer_recall=recall,
                              transfer_precision=float((alarm & pos).sum()/max(1, (alarm & (pos|neg)).sum())),
                              eligible=fpr <= CLASSIFIER_FPR and precision >= CLASSIFIER_PRECISION))
    eligible = [row for row in trace if row["eligible"]]
    if eligible:
        choices["Guarded_F1"] = max(eligible, key=lambda row: (row["inner_f1"], row["inner_ap"]))
    else:
        choices["Guarded_F1"] = min(trace, key=lambda row: (
            max(row["classifier_fpr"]-CLASSIFIER_FPR, 0.)+max(CLASSIFIER_PRECISION-row["classifier_precision"],0.),
            -row["inner_f1"],
        ))
        choices["Guarded_F1"]["constraint_fallback"] = True
    choices["Guarded_transfer"] = max(trace, key=lambda row: (
        row["transfer_recall"], row["inner_ap"], row["transfer_precision"]))
    metrics, thresholds, class_metrics, out = [], [], [], {}
    for policy, row in choices.items():
        p, q = retrieve_outer_fit_scores(folder, row["source"], outer, row["model"], fit, planned, classes)
        out[policy] = q
        item, detail, _ = classification_rows(all_y[held], q.argmax(1), classes)
        metrics.append(dict(model=policy, fold=outer, **item, transfer_ap=rank(all_y[held], q, classes)[1]))
        class_metrics.extend(detail.assign(model=policy, fold=outer).to_dict("records"))
        thresholds.extend(threshold_rows(outer, policy, all_y[held], q, y, p, classes))
    save_csv(pd.DataFrame(trace), folder, f"guarded_inner_choices_o{outer}.csv")
    save_csv(pd.DataFrame(metrics), folder, f"guarded_o{outer}_metrics.csv")
    save_csv(pd.DataFrame(thresholds), folder, f"guarded_o{outer}_thresholds.csv")
    save_csv(pd.DataFrame(class_metrics), folder, f"guarded_o{outer}_classes.csv")
    write_scores(folder / f"guarded_o{outer}_evaluation.npz", [], **out)
    (folder / f"guarded_o{outer}_chosen.json").write_text(json.dumps(choices, indent=2, ensure_ascii=False)+"\n")
    return choices


def temporal_thresholds(folder, frame, labels, classes, outer):
    fit, held, planned = training_partitions(frame, outer, folder)
    truth_parts = []
    scores = {"_time_F0": [], "_time_time": []}
    for i in range(3):
        with np.load(folder / f"extended_o{outer}_i{i+1}.npz") as f:
            mask = f["_time_mask"]
            truth_parts.append(labels[fit[planned == i]][mask])
            for name in scores:
                scores[name].append(f[name])
    with np.load(folder / f"extended_o{outer}_fixed.npz") as f:
        held_truth = labels[held][f["_time_mask"]]
        data = []
        for name, values in scores.items():
            data.extend(threshold_rows(outer, name, held_truth, f[name], np.concatenate(truth_parts),
                                       np.concatenate(values), classes))
    return data


def run(folder):
    frame, classes = load_data()
    y = pd.Index(classes).get_indexer(frame["behavior"])
    temporal = []
    for fold in range(1, 6):
        if not (folder/f"guarded_o{fold}_chosen.json").exists():
            choices = choose(folder, frame, y, classes, fold)
            print(f"{fold}: {[x['model'] for x in choices.values()]}", flush=True)
        temporal.extend(temporal_thresholds(folder, frame, y, classes, fold))
    aggregate(folder, "guarded")
    save_csv(pd.DataFrame(temporal), folder, "temporal_thresholds.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
