"""Nested Pareto optimization, failure policies, and leakage-safe ensembles."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import classification_rows, load_data
from behavior_failure_models import DISTANCES, KS, VOTES, FeatureMap, NeighborModel, fit_and_score
from behavior_failure_nested import aggregate, cutoff, rank, score_scope, threshold_rows, training_partitions, write_scores
from pca_practice import save_csv
from softmax_regression import cuda_device

TRIALS_PER_OUTER = 6  # at most 30 trials per family over five independent outer folds
BOOSTING_FAMILIES = ("XGBoost", "LightGBM", "CatBoost")
KNN_BASE = dict(k=15, metric="euclidean", vote="uniform", balance="none")


def boosting_params(trial, family):
    d = trial.suggest_int("depth", 4, 8)
    n = trial.suggest_int("trees", 70, 150, step=20)
    rate = trial.suggest_float("learning_rate", .035, .16, log=True)
    bias = trial.suggest_float("regularization", .01, 4., log=True)
    rows = trial.suggest_float("row_fraction", .75, 1.)
    cols = trial.suggest_float("feature_fraction", .75, 1.)
    leaf = trial.suggest_int("leaf_floor", 10, 35, step=5)
    if family == "XGBoost":
        return dict(max_depth=d, n_estimators=n, learning_rate=rate, reg_alpha=bias/10,
                    reg_lambda=bias, subsample=rows, colsample_bytree=cols, min_child_weight=leaf/5)
    if family == "LightGBM":
        return dict(max_depth=d, n_estimators=n, learning_rate=rate, reg_alpha=bias/10, reg_lambda=bias,
                    subsample=rows, subsample_freq=1, colsample_bytree=cols, min_child_samples=leaf,
                    num_leaves=min(63, 2**d-1))
    return dict(depth=d, iterations=n, learning_rate=rate, l2_leaf_reg=bias, min_data_in_leaf=leaf,
                subsample=rows, rsm=cols, bootstrap_type="Bernoulli", grow_policy="Depthwise")


def knn_params(trial):
    return dict(k=trial.suggest_categorical("k", KS),
                metric=trial.suggest_categorical("metric", DISTANCES),
                vote=trial.suggest_categorical("vote", VOTES),
                balance=trial.suggest_categorical("balance", ("none", "rare_sqrt", "inverse_frequency", "local_density")))


class InnerPredictions:
    """Share fitted feature maps and neighbor searches across candidates on one outer training split."""
    def __init__(self, frame, y, fit, held, planned, classes, device, seed=42):
        self.frame, self.y, self.fit, self.held = frame, y, fit, held
        self.classes, self.device = classes, device
        self.seed = seed
        self.splits = {i: (fit[planned != i], fit[planned == i]) for i in range(3)}
        self.splits["outer"] = fit, held
        self.planned = planned
        self.features = {}
        self.neighbors = {}

    def feature_set(self, split, feature):
        key = (split, feature)
        if key not in self.features:
            ids, check = self.splits[split]
            a, b = self.frame.iloc[ids], self.frame.iloc[check]
            mapper = FeatureMap(a).fit(a, feature, self.device, self.seed)
            self.features[key] = (mapper, mapper.transform(a), mapper.transform(b))
        return self.features[key]

    def predict(self, split, family, params, feature="F0", save_model=None):
        mapper, x, q = self.feature_set(split, feature)
        rows, _ = self.splits[split]
        y = self.y[rows]
        if family == "KNN":
            key = split, feature, params["metric"]
            if key not in self.neighbors:
                model = NeighborModel(x, y, params["metric"])
                self.neighbors[key] = model, model.query(q, max(KS))
            model, nearby = self.neighbors[key]
            score = model.vote(nearby, params["k"], params["vote"], params["balance"])
        else:
            estimator_params = params.copy()
            weight = None
            if estimator_params.pop("cost_sensitive", False):
                frequency = np.bincount(y)
                weight = np.sqrt(frequency.max()/frequency).clip(max=5.)[y]
            score, model, _ = fit_and_score(family, x, y, q, self.device, seed=self.seed, params=estimator_params,
                                           weight=weight)
        if save_model is not None:
            save_model(mapper, model)
        return score

    def oof(self, family, params, feature="F0"):
        result = np.zeros((len(self.fit), len(self.classes)), dtype=np.float32)
        for i in range(3):
            result[self.planned == i] = self.predict(i, family, params, feature)
        return result


def criterion(y, p, classes):
    f1, ap = rank(y, p, classes)
    pos, neg, scores = score_scope(y, p, classes, "transfer_vs_nonfailure")
    selected = scores > cutoff(scores[neg], .01)
    return f1, ap, float(selected[pos].mean())


def study(context, family, outer, folder, feature):
    path = folder.resolve() / "optuna.sqlite3"
    study = optuna.create_study(
        study_name=f"outer{outer}_{family}", directions=("maximize", "maximize", "maximize"),
        sampler=optuna.samplers.TPESampler(seed=42+outer, n_startup_trials=2),
        storage=f"sqlite:///{path}", load_if_exists=True,
    )
    y, classes = context.y[context.fit], context.classes
    if not study.trials:
        if family == "KNN":
            study.enqueue_trial(KNN_BASE)
        else:
            study.enqueue_trial(dict(depth=6, trees=110, learning_rate=.08, regularization=1.,
                                     row_fraction=1., feature_fraction=1., leaf_floor=20))

    def evaluate(trial):
        params = knn_params(trial) if family == "KNN" else boosting_params(trial, family)
        trial.set_user_attr("estimator_params", params)
        p = context.oof(family, params, feature)
        return criterion(y, p, classes)

    used = sum(t.state is not optuna.trial.TrialState.WAITING for t in study.trials)
    study.optimize(evaluate, n_trials=max(0, TRIALS_PER_OUTER-used), gc_after_trial=True)
    rows = []
    for trial in study.trials:
        if trial.state is optuna.trial.TrialState.COMPLETE:
            rows.append(dict(fold=outer, family=family, trial=trial.number, feature=feature,
                             macro_f1=trial.values[0], transfer_ap=trial.values[1], recall_fpr1=trial.values[2],
                             pareto=trial.number in {x.number for x in study.best_trials},
                             parameters=json.dumps(trial.user_attrs["estimator_params"], sort_keys=True)))
    front = study.best_trials
    selected = {
        "F1": max(front, key=lambda t: (t.values[0], t.values[1], t.values[2])),
        "AP": max(front, key=lambda t: (t.values[1], t.values[2], t.values[0])),
    }
    return rows, {goal: trial.user_attrs["estimator_params"] for goal, trial in selected.items()}


def retrieve_outer_fit_scores(folder, prefix, outer, name, fit, planned, classes):
    scores = np.zeros((len(fit), len(classes)), dtype=np.float32)
    for i in range(3):
        with np.load(folder / f"{prefix}_o{outer}_i{i+1}.npz") as file:
            scores[planned == i] = file[name]
    with np.load(folder / f"{prefix}_o{outer}_fixed.npz") as file:
        held = file[name].copy()
    return scores, held


def add_ensemble(inner, outer_scores, prefixes, y, partition, classes):
    p = [inner[name] for name in prefixes]
    q = [outer_scores[name] for name in prefixes]
    a, b = [x.argmax(axis=1) == y for x in p[:2]]
    evidence = dict(
        a=prefixes[0], b=prefixes[1], third=prefixes[2], disagreement=float((p[0].argmax(1)!=p[1].argmax(1)).mean()),
        a_unique_correct=float((a & ~b).mean()), b_unique_correct=float((b & ~a).mean()),
    )
    evidence["eligible"] = min(evidence["a_unique_correct"], evidence["b_unique_correct"]) >= .01
    if not evidence["eligible"]:
        return evidence
    eye = np.eye(len(classes))
    for name, destination, predictions in (("fit", inner, p), ("held", outer_scores, q)):
        soft = np.mean(predictions, axis=0)
        destination["Ensemble_soft"] = soft
        # The all-disagree tie has a fixed confidence-based rule.
        hard = np.mean([eye[x.argmax(axis=1)] for x in predictions], axis=0)
        destination["Ensemble_hard"] = .999*hard+.001*soft
    x, hold = np.column_stack(p), np.column_stack(q)
    oof = np.zeros_like(p[0])
    for i in range(3):
        val = partition == i
        fit_model = LogisticRegression(C=.5, max_iter=400).fit(x[~val], y[~val])
        oof[val] = fit_model.predict_proba(x[val])
    inner["Stacking"] = oof
    outer_scores["Stacking"] = LogisticRegression(C=.5, max_iter=400).fit(x, y).predict_proba(hold)
    return evidence


def optimize_outer(frame, y, classes, device, folder, outer):
    fit, held, planned = training_partitions(frame, outer, folder)
    context = InnerPredictions(frame, y, fit, held, planned, classes, device)
    screen = pd.read_csv(folder / f"inner_model_selection_o{outer}.csv")
    ext = pd.read_csv(folder / f"extended_inner_model_selection_o{outer}.csv")
    top = screen.loc[screen["model"].isin(BOOSTING_FAMILIES)].sort_values("inner_macro_f1", ascending=False).iloc[0]["model"]
    boost_feature = "F0"
    if top == "LightGBM":
        comparable = ext.loc[ext["model"].str.fullmatch(r"LightGBM_F[0-6]")]
        boost_feature = comparable.sort_values("inner_macro_f1", ascending=False).iloc[0]["model"].split("_")[1]
    inner, results, chosen, rows = {}, {}, {}, []
    for family, feature in (("KNN", "F0"), (top, boost_feature)):
        log, options = study(context, family, outer, folder, feature)
        rows.extend(log)
        for goal, params in options.items():
            key = f"Optuna_{'KNN' if family=='KNN' else 'Boosting'}_{goal}"
            chosen[key] = dict(family=family, feature=feature, parameters=params)
            inner[key] = context.oof(family, params, feature)
            results[key] = context.predict("outer", family, params, feature)
    existing = [
        ("F1_screen", "screen", screen.sort_values("inner_macro_f1", ascending=False).iloc[0]["model"]),
        ("AP_screen", "screen", screen.sort_values("inner_transfer_ap", ascending=False).iloc[0]["model"]),
        ("F1_extensions", "extended", ext.loc[~ext["model"].str.contains("F7")].sort_values("inner_macro_f1", ascending=False).iloc[0]["model"]),
        ("AP_extensions", "extended", ext.loc[~ext["model"].str.contains("F7")].sort_values("inner_transfer_ap", ascending=False).iloc[0]["model"]),
        ("MLP_base", "extended", "MLP_none"),
    ]
    for key, prefix, name in existing:
        inner[key], results[key] = retrieve_outer_fit_scores(folder, prefix, outer, name, fit, planned, classes)
        chosen[key] = dict(family=key, source=prefix, model=name)

    evidence = add_ensemble(inner, results, ("Optuna_KNN_F1", "Optuna_Boosting_F1", "MLP_base"),
                            y[fit], planned, classes)
    chosen["ensemble_diagnostics"] = evidence
    candidate_names = tuple(results)
    for goal, col in (("F1", 0), ("AP", 1)):
        candidate = max(candidate_names, key=lambda name: criterion(y[fit], inner[name], classes)[col])
        key = f"Nested_final_{goal}"
        inner[key], results[key] = inner[candidate], results[candidate]
        chosen[key] = dict(candidate=candidate, **chosen.get(candidate, {}))

    # Paired fixed-recipe ablation with each component toggled separately.
    parts = (
        ("Ablation_knn_uniform", KNN_BASE, "F0"),
        ("Ablation_distance_weight", {**KNN_BASE, "vote":"inverse"}, "F0"),
        ("Ablation_mahalanobis", {**KNN_BASE, "metric":"mahalanobis"}, "F0"),
        ("Ablation_class_weight", {**KNN_BASE, "balance":"rare_sqrt"}, "F0"),
        ("Ablation_GMM_features", KNN_BASE, "F4"),
        ("Ablation_combined", chosen["Optuna_KNN_F1"]["parameters"], "F0"),
    )
    for name, params, feature in parts:
        inner[name] = context.oof("KNN", params, feature)
        results[name] = context.predict("outer", "KNN", params, feature)
    with np.load(folder / f"baseline_fold_{outer}.npz") as values:
        results["Baseline_KNN"] = values["KNN"]

    summaries, detail_rows, thresholds = [], [], []
    for name, scores in results.items():
        values, detail, _ = classification_rows(y[held], scores.argmax(axis=1), classes)
        _, ap = rank(y[held], scores, classes)
        summaries.append(dict(model=name, fold=outer, **values, transfer_ap=ap))
        detail_rows.extend(detail.assign(model=name, fold=outer).to_dict("records"))
        if name in inner:
            thresholds.extend(threshold_rows(outer, name, y[held], scores, y[fit], inner[name], classes))
    for kind, values in (("metrics", summaries), ("classes", detail_rows), ("thresholds", thresholds), ("trials", rows)):
        save_csv(pd.DataFrame(values), folder, f"optimize_o{outer}_{kind}.csv")
    write_scores(folder / f"optimize_o{outer}_evaluation.npz", [], **results)
    (folder / f"outer{outer}_chosen.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=2)+"\n")
    print(f"Outer {outer} completed {top} {boost_feature}: {chosen['Nested_final_F1']['candidate']}, "
          f"{chosen['Nested_final_AP']['candidate']}", flush=True)


def run(folder, folds):
    start = time.perf_counter()
    frame, classes = load_data()
    y = pd.Index(classes).get_indexer(frame["behavior"])
    device, _, _ = cuda_device()
    for outer in folds:
        if not (folder / f"outer{outer}_chosen.json").exists():
            optimize_outer(frame, y, classes, device, folder, outer)
        aggregate(folder, "optimize")
    tables = sorted(folder.glob("optimize_o*_trials.csv"))
    if tables:
        save_csv(pd.concat([pd.read_csv(p) for p in tables]), folder, "optuna_trials.csv")
    print(f"Optimization completed in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=2):
        run(args.output, args.folds)
