"""Verify nested outputs and render comparisons from measured folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import (
    EDA, INPUTS, GRASP_FAILURE, TRANSFER_FAILURE, binary_scores, classification_rows, digest, load_data,
)
from behavior_failure_nested import score_scope, training_partitions
from pca_practice import save_csv
from softmax_error_diagnostics import configure_plots

SEED = 242
REPEATS = 300


def read(folder, name):
    return pd.read_csv(folder / f"{name}.csv")


def collect_oof(folder, frame, prefix):
    result = {}
    available = []
    for outer in range(1, 6):
        with np.load(folder / f"{prefix}_o{outer}_evaluation.npz") as f:
            available.append(set(f.files)-{"_log"})
    common = set.intersection(*available)
    for outer in range(1, 6):
        held = frame["fold"].eq(outer).to_numpy()
        with np.load(folder / f"{prefix}_o{outer}_evaluation.npz") as f:
            for name in common:
                p = result.setdefault(name, np.full((len(frame), f[name].shape[1]), np.nan, dtype=np.float32))
                p[held] = f[name]
    for name, p in result.items():
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1., atol=5e-6):
            raise ValueError(f"Invalid OOF coverage or probabilities for {name}.")
    return result, sorted(set.union(*available)-common)


def audit_design(frame, folder):
    expected = json.loads((folder/"input_hashes.json").read_text())
    if expected != {str(p.relative_to(EDA)): digest(p) for p in INPUTS}:
        raise ValueError("The evaluated dataset does not match the baseline input versions.")
    manifest = pd.read_csv(INPUTS[1])
    outside = manifest.loc[manifest["split"].ne("Training")]
    for key in ("source_file", "video_id"):
        if not set(frame[key]).isdisjoint(outside[key]):
            raise ValueError(f"Training intersects the protected dataset by {key}.")
        if frame.groupby(key)["fold"].nunique().max() != 1:
            raise ValueError(f"Outer folds overlap by {key}.")
    rows = []
    for outer in range(1, 6):
        fit, held, plan = training_partitions(frame, outer, folder)
        for j in range(3):
            train, val = frame.iloc[fit[plan != j]], frame.iloc[fit[plan == j]]
            hold = frame.iloc[held]
            for key in ("source_file", "video_id"):
                if any(not set(a[key]).isdisjoint(b[key]) for a, b in ((train, val), (train, hold), (val, hold))):
                    raise ValueError(f"Nested fold {outer}/{j+1} leaks by {key}.")
            rows.append(dict(outer=outer, inner=j+1, inner_fit_rows=len(train), inner_fit_video=train["video_id"].nunique(),
                             inner_val_rows=len(val), inner_val_video=val["video_id"].nunique(),
                             outer_rows=len(hold), outer_video=hold["video_id"].nunique(), overlap=0))
    save_csv(pd.DataFrame(rows), folder, "split_verification.csv")
    support = frame.groupby(["fold", "behavior"]).agg(rows=("source_file", "size"), videos=("video_id", "nunique"))
    save_csv(support.reset_index(), folder, "outer_class_support.csv")
    trials = read(folder, "optuna_trials")
    if len(trials) != 60 or not trials.groupby(["fold", "family"]).size().eq(6).all() or trials.duplicated(
        ["fold", "family", "trial"]
    ).any():
        raise ValueError("Trial accounting does not match the capped five-fold schedule.")
    sensitivity = read(folder, "seed_sensitivity")
    if (len(sensitivity) != 10 or not sensitivity.groupby("model")["fold"].nunique().eq(5).all()
            or set(sensitivity["seed"]) != {43}):
        raise ValueError("The second-seed comparison must cover both policies and all outer folds.")
    replay = read(folder, "saved_model_replay_check")
    if len(replay) != 9 or not replay["argmax_agreement"].eq(1.).all():
        raise ValueError("The serialized pipelines did not reproduce the outer-fold predictions.")
    return dict(complete_trials=trials.groupby("family").size().to_dict(), robustness_seed=43,
                robustness_policy_folds=len(sensitivity), reloaded_model_checks=len(replay))


class PairedMetrics:
    def __init__(self, y, p, classes):
        self.y = y
        self.pred = p.argmax(axis=1)
        self.correct = y == self.pred
        self.nclasses = len(classes)
        i = classes.index(TRANSFER_FAILURE)
        self.transfer = y == i
        self.pred_transfer = self.pred == i
        self.fail = np.isin(y, (i, classes.index(GRASP_FAILURE)))
        self.pred_fail = np.isin(self.pred, (i, classes.index(GRASP_FAILURE)))
        score = p[:, i]
        self.order = np.argsort(-score, kind="stable")
        ranked = score[self.order]
        self.ties = np.r_[0, np.flatnonzero(np.diff(ranked))+1]
        self.sorted_positive = self.transfer[self.order]

    def weighted(self, weights):
        y_count = np.bincount(self.y, weights=weights, minlength=self.nclasses)
        p_count = np.bincount(self.pred, weights=weights, minlength=self.nclasses)
        hits = np.bincount(self.y[self.correct], weights=weights[self.correct], minlength=self.nclasses)
        f1 = (2*hits/np.maximum(y_count+p_count, 1)).mean()
        true_fail = weights[self.fail].sum()
        recall = weights[self.fail & self.pred_fail].sum()/max(true_fail, 1)
        true_transfer = weights[self.transfer].sum()
        transfer_recall = weights[self.transfer & self.pred_transfer].sum()/max(true_transfer, 1)
        reordered = weights[self.order]
        positives = np.add.reduceat(reordered*self.sorted_positive, self.ties)
        all_weights = np.add.reduceat(reordered, self.ties)
        precision = positives.cumsum()/np.maximum(all_weights.cumsum(), 1)
        ap = np.dot(precision, positives)/max(true_transfer, 1)
        return np.array((f1, recall, transfer_recall, ap))


def paired_bootstrap(frame, y, scores, classes, folder):
    names = [name for name in ("Baseline_KNN", "Nested_final_F1", "Nested_final_AP", "Guarded_F1",
                              "Guarded_transfer", "Ensemble_soft", "Ensemble_weighted", "LightGBM_F6_joint",
                              "Stacking", "Ablation_knn_uniform", "Ablation_distance_weight",
                              "Ablation_mahalanobis", "Ablation_GMM_features", "Ablation_class_weight",
                              "Ablation_combined") if name in scores]
    measures = {name: PairedMetrics(y, scores[name], classes) for name in names}
    _, groups = np.unique(frame["video_id"].to_numpy(), return_inverse=True)
    number = int(groups.max())+1
    rng = np.random.default_rng(SEED)
    draws = np.empty((REPEATS, len(names), 4))
    for i in range(REPEATS):
        counts = np.bincount(rng.integers(number, size=number), minlength=number)
        weights = counts[groups]
        for j, name in enumerate(names):
            draws[i, j] = measures[name].weighted(weights)
    exact = {name: v.weighted(np.ones(len(y))) for name, v in measures.items()}
    target = classes.index(TRANSFER_FAILURE)
    for name in names:
        expected = average_precision_score(y == target, scores[name][:, target])
        if not np.isclose(exact[name][3], expected, atol=1e-10):
            raise ValueError(f"Weighted AP audit failed for {name}.")
    rows = []
    for j, name in enumerate(names):
        if name == "Baseline_KNN":
            continue
        base = "Ablation_knn_uniform" if name.startswith("Ablation_") and name != "Ablation_knn_uniform" else "Baseline_KNN"
        if base not in names:
            base = "Baseline_KNN"
        delta = draws[:, j]-draws[:, names.index(base)]
        lower, upper = np.quantile(delta, (.025,.975), axis=0)
        for k, metric in enumerate(("macro_f1", "failure_recall", "transfer_recall", "transfer_ap")):
            rows.append(dict(model=name, reference=base, metric=metric,
                             delta=exact[name][k]-exact[base][k], ci_low=lower[k], ci_high=upper[k],
                             paired_video_bootstrap=REPEATS))
    save_csv(pd.DataFrame(rows), folder, "paired_bootstrap.csv")


def held_metrics(frame, classes, scores, folder):
    y = pd.Index(classes).get_indexer(frame["behavior"])
    sums, class_scores, confusions = [], [], []
    for name, p in scores.items():
        summary, detail, matrix = classification_rows(y, p.argmax(axis=1), classes)
        transfer = classes.index(TRANSFER_FAILURE)
        sums.append(dict(model=name, **summary, **binary_scores(y==transfer, p[:,transfer])))
        for i, label in enumerate(classes):
            measure = binary_scores(y == i, p[:, i])
            detail.loc[i, list(measure)] = list(measure.values())
            for j, pred in enumerate(classes):
                confusions.append(dict(model=name, actual=label, predicted=pred, count=int(matrix[i,j])))
        class_scores.extend(detail.assign(model=name).to_dict("records"))
    save_csv(pd.DataFrame(sums), folder, "final_oof_metrics.csv")
    save_csv(pd.DataFrame(class_scores), folder, "final_oof_class_metrics.csv")
    save_csv(pd.DataFrame(confusions), folder, "final_oof_confusions.csv")
    paired_bootstrap(frame, y, scores, classes, folder)


def threshold_summary(folder):
    tables = []
    for stage in ("screen", "extended", "optimize", "guarded", "temporal", "supplement"):
        f = read(folder, f"{stage}_thresholds")
        if stage in ("screen", "optimize"):
            f = f.loc[f["model"].ne("Baseline_KNN")]
        if (f["inner_fpr"]-f["target_fpr"] > 1e-12).any():
            raise ValueError(f"Training-only threshold breached its calibration FPR in {stage}.")
        total = f.groupby(["model","scope","target_fpr"], as_index=False)[["tp","fp","positives","negatives"]].sum()
        fold_count = f.groupby(["model","scope","target_fpr"], as_index=False)["fold"].nunique()
        total = total.merge(fold_count, on=["model","scope","target_fpr"], validate="1:1")
        total["recall"] = total["tp"]/total["positives"]
        total["realized_fpr"] = total["fp"]/total["negatives"]
        total["precision"] = total["tp"]/(total["tp"]+total["fp"]).clip(lower=1)
        tables.append(total.assign(stage=stage))
    result = pd.concat(tables, ignore_index=True)
    save_csv(result, folder, "threshold_operating_points.csv")
    return result


def paired_alarm_bootstrap(frame, classes, scores, folder):
    scope = "transfer_vs_nonfailure"
    candidates = {"Baseline_KNN": "supplement", "Guarded_F1": "guarded", "Guarded_transfer": "guarded",
                  "Nested_final_F1": "optimize", "Nested_final_AP": "optimize"}
    y = pd.Index(classes).get_indexer(frame["behavior"])
    _, groups = np.unique(frame["video_id"].to_numpy(), return_inverse=True)
    size = int(groups.max())+1
    alarms = {}
    for name, stage in candidates.items():
        table = pd.read_csv(folder/f"{stage}_thresholds.csv", float_precision="round_trip")
        table = table.loc[table["model"].eq(name) & table["scope"].eq(scope) & table["target_fpr"].eq(.01)]
        pos, neg, probability = score_scope(y, scores[name], classes, scope)
        alarm = np.zeros(len(frame), dtype=bool)
        for row in table.itertuples():
            held = frame["fold"].eq(row.fold).to_numpy()
            alarm[held] = probability[held] > row.threshold
        if (int((alarm & pos).sum()), int((alarm & neg).sum())) != (table["tp"].sum(), table["fp"].sum()):
            raise ValueError(f"Could not reproduce locked alarm decisions for {name}.")
        alarms[name] = np.stack([np.bincount(groups[mask], minlength=size) for mask in (alarm & pos, alarm & neg)])
    count = np.stack([np.bincount(groups[mask], minlength=size) for mask in (pos, neg)])

    def metrics(weights):
        tp_fp = np.array([part @ weights for part in alarms.values()])
        return np.column_stack((tp_fp/(count @ weights), tp_fp[:, 0]/tp_fp.sum(1).clip(min=1)))

    rng = np.random.default_rng(SEED)
    values = metrics(np.ones(size, dtype=int))
    draws = np.stack([metrics(np.bincount(rng.integers(size, size=size), minlength=size))
                      for _ in range(REPEATS)])
    rows = []
    for i, model in enumerate(alarms):
        for j, metric in enumerate(("recall", "realized_fpr", "precision")):
            low, high = np.quantile(draws[:, i, j]-draws[:, 0, j], (.025, .975))
            rows.append(dict(model=model, reference="Baseline_KNN", target_fpr=.01, metric=metric,
                             value=values[i, j], delta=values[i, j]-values[0, j],
                             ci_low=low, ci_high=high, paired_video_bootstrap=REPEATS))
    save_csv(pd.DataFrame(rows), folder, "paired_transfer_alarm_bootstrap.csv")


def bar(axis, names, values, title, xlabel):
    axis.barh(names, values)
    axis.invert_yaxis()
    axis.set(title=title, xlabel=xlabel)
    axis.grid(axis="x", alpha=.2)


def charts(frame, classes, scores, thresholds, folder):
    configure_plots()
    screen, ext, opt = (read(folder, f"{kind}_comparison") for kind in ("screen", "extended", "optimize"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    k = screen[screen["model"].str.fullmatch(r"KNN_euclidean_uniform_k\d+")]
    k = k.assign(k=k["model"].str.extract(r"k(\d+)")[0].astype(int)).sort_values("k")
    axes[0].plot(k["k"], k["macro_f1"], "o-", label="Macro F1")
    axes[0].plot(k["k"], k["transfer_ap"], "o-", label="Transfer failure AP")
    axes[0].set(xlabel="k", title="Fixed geometry, uniform votes")
    axes[0].legend()
    supplemental = read(folder, "supplement_metrics").groupby("model", as_index=False).mean(numeric_only=True)
    projection = read(folder, "pca_latent_fixed_comparison").groupby("model", as_index=False).mean(numeric_only=True)
    features = pd.concat([ext.loc[ext["model"].str.startswith("LightGBM_F")],
                          projection, supplemental.loc[supplemental["model"].str.startswith("LightGBM_F")]])
    bar(axes[1], features["model"].str.removeprefix("LightGBM_"), features["macro_f1"], "Feature comparison", "Macro F1")
    ablation = opt.loc[opt["model"].str.startswith("Ablation_")]
    bar(axes[2], ablation["model"].str.removeprefix("Ablation_"), ablation["macro_f1"], "KNN ablations", "Macro F1")
    fig.savefig(folder/"features_and_ablation.png", dpi=150)
    plt.close(fig)

    targets = [n for n in ("Baseline_KNN", "Nested_final_F1", "Nested_final_AP", "Guarded_F1",
                           "Guarded_transfer") if n in scores]
    y = pd.Index(classes).get_indexer(frame["behavior"])
    i = classes.index(TRANSFER_FAILURE)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    fold = pd.concat([read(folder, "optimize_metrics"), read(folder, "guarded_metrics")])
    for name in targets:
        p, r, _ = precision_recall_curve(y==i, scores[name][:,i])
        axes[0].plot(r, p, label=name)
        stage = {"Baseline_KNN": "supplement", "Guarded_F1": "guarded", "Guarded_transfer": "guarded"}.get(name, "optimize")
        selected = thresholds.loc[thresholds["stage"].eq(stage)
                                  & thresholds["model"].eq(name)
                                  & thresholds["scope"].eq("transfer_vs_nonfailure")]
        axes[1].plot(selected["realized_fpr"], selected["recall"], "o-", label=name)
        f = fold.loc[fold["model"].eq(name)].sort_values("fold")
        axes[2].plot(f["fold"], f["macro_f1"], "o-", label=name)
    axes[0].axhline((y==i).mean(), linestyle=":", color="black")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Transfer failure OOF PR", ylim=(0, .35))
    axes[1].set(xlabel="Realized outer false positive rate", ylabel="Recall", title="Threshold fixed on inner OOF")
    axes[2].set(xlabel="Outer fold", ylabel="Macro F1", title="Fold comparison", xticks=range(1,6))
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.savefig(folder/"nested_failure_comparison.png", dpi=150)
    plt.close(fig)

    trials = read(folder, "optuna_trials")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for family, family_data in trials.groupby("family"):
        for fold_index, rows in family_data.groupby("fold"):
            axes[0].plot(rows["trial"], rows["macro_f1"].cummax(), ".-", alpha=.65,
                         label=f"{family} F{fold_index}")
        axes[1].scatter(family_data["macro_f1"], family_data["transfer_ap"], alpha=.3)
        front = family_data.loc[family_data["pareto"]]
        axes[1].scatter(front["macro_f1"], front["transfer_ap"], label=family, s=25)
    axes[0].set(xlabel="Trial", ylabel="Best inner Macro F1", title="Optimization history")
    axes[1].set(xlabel="Inner Macro F1", ylabel="Inner transfer failure AP", title="Inner Pareto points by fold")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    fig.savefig(folder/"optuna_history_pareto.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), layout="constrained")
    for axis, name in zip(axes, ("Baseline_KNN", "Nested_final_F1", "Nested_final_AP")):
        count = confusion_matrix(y, scores[name].argmax(axis=1), labels=np.arange(len(classes)))
        ratio = count/count.sum(axis=1, keepdims=True)
        axis.imshow(ratio, vmin=0, vmax=1, cmap="Blues")
        for a in range(len(classes)):
            for b in range(len(classes)):
                axis.text(b,a,f"{ratio[a,b]:.2f}",ha="center",va="center",
                          color="white" if ratio[a,b]>.55 else "black", fontsize=8)
        axis.set(title=name, xlabel="Predicted", xticks=range(len(classes)), yticks=range(len(classes)),
                 xticklabels=classes, yticklabels=classes)
        axis.tick_params(axis="x", labelrotation=60)
    fig.savefig(folder/"final_confusions.png", dpi=150)
    plt.close(fig)

    benchmark_file = folder/"inference_benchmark.csv"
    if benchmark_file.exists():
        values = pd.read_csv(benchmark_file)
        single = values.loc[values["batch"].eq(1)].sort_values("p95_ms")
        label = single["model"]+" "+single["backend"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        bar(axes[0], label, single["p95_ms"], "Batch 1", "P95 (ms)")
        bar(axes[1], label, single["peak_rss_mib"], "Batch 1", "Process RSS (MiB)")
        fig.savefig(folder/"inference_latency_memory.png", dpi=150)
        plt.close(fig)


def run(folder):
    frame, classes = load_data()
    execution_checks = audit_design(frame, folder)
    scores, partial = collect_oof(folder, frame, "optimize")
    guarded, partial_guarded = collect_oof(folder, frame, "guarded")
    supplement, partial_supplement = collect_oof(folder, frame, "supplement")
    scores.update(guarded)
    scores.update(supplement)
    partial.extend(partial_guarded)
    partial.extend(partial_supplement)
    print("Complete OOF candidates:", len(scores), "partial:", partial, flush=True)
    held_metrics(frame, classes, scores, folder)
    thresholds = threshold_summary(folder)
    paired_alarm_bootstrap(frame, classes, scores, folder)
    charts(frame, classes, scores, thresholds, folder)
    (folder/"result_audit.json").write_text(json.dumps(dict(
        aligned_rows=len(frame), videos=frame["video_id"].nunique(), folds=sorted(frame["fold"].unique().tolist()),
        oof_models=sorted(scores), incomplete_oof_models=partial,
        bootstrap_replicates=REPEATS, **execution_checks,
        cross_split_source_and_video_overlap=0, final_thresholds_calibrated_on_inner_only=True,
    ), ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
