"""Fold-local features, causal two-frame inputs, balancing and hierarchy ablations."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import GRASP, GRASP_FAILURE, TRANSFER, TRANSFER_FAILURE, binary_scores, classification_rows, load_data
from behavior_failure_models import FEATURES, FeatureMap, NeighborModel, fit_and_score
from behavior_failure_nested import aggregate, rank, read_scores, threshold_rows, timed_fit, training_partitions, write_scores
from pca_practice import JOINTS, save_csv
from softmax_regression import cuda_device

HIERARCHY = ("Logistic", "KNN", "MLP", "RandomForest", "XGBoost", "LightGBM")
BALANCING = ("none", "weighted_ce", "random_oversampling", "random_undersampling", "weighted_random_sampler", "focal")


def temporal_features(frame):
    ordered = frame.loc[frame["timestamp"].notna()].sort_values(["video_id", "timestamp", "source_file"])
    groups = ordered.groupby("video_id", sort=False)
    elapsed = groups["timestamp"].diff()
    previous = groups[JOINTS].shift().add_prefix("previous_")
    delta = groups[JOINTS].diff().add_prefix("delta_")
    rate = delta.div(elapsed.where(elapsed > 0), axis=0).set_axis([f"recorded_rate_{name}" for name in JOINTS], axis=1)
    table = pd.concat([previous, delta, rate], axis=1)
    table["delta_norm"] = np.linalg.norm(delta.to_numpy(), axis=1)
    table["time_gap_recorded"] = elapsed
    table.loc[~(elapsed > 0), :] = np.nan
    return frame.join(table)


def probabilities(name, x, y, q, device, params=None, weight=None):
    if name == "KNN":
        model = NeighborModel(x, y, "euclidean")
        return model.vote(model.query(q, 15), 15), {}
    return timed_fit(lambda: fit_and_score(name, x, y, q, device, params=params, weight=weight))


def coarse_labels(classes):
    label = {"이송 위치로 이동": 0, GRASP: 1, GRASP_FAILURE: 1, TRANSFER: 2, TRANSFER_FAILURE: 2, "상품 하역": 3}
    return np.array([label[c] for c in classes])


def hierarchy(name, x, y, q, classes, device):
    coarse = coarse_labels(classes)
    stage, timing = probabilities(name, x, coarse[y], q, device)
    p = np.zeros((len(q), len(classes)), dtype=np.float32)
    oracle = np.zeros((len(q), 2), dtype=np.float32)
    elapsed = dict(timing)
    for index in range(4):
        labels = np.flatnonzero(coarse == index)
        if len(labels) == 1:
            p[:, labels[0]] = stage[:, index]
            continue
        valid = np.isin(y, labels)
        failed = classes.index(GRASP_FAILURE if index == 1 else TRANSFER_FAILURE)
        normal = int(labels[labels != failed][0])
        # Positive class index is always the stage's failure label.
        conditional, metrics = probabilities(name, x[valid], (y[valid] == failed).astype(int), q, device)
        oracle[:, index-1] = conditional[:, 1]
        p[:, normal] = stage[:, index]*conditional[:, 0]
        p[:, failed] = stage[:, index]*conditional[:, 1]
        for key in ("fit_seconds", "score_seconds"):
            elapsed[key] = elapsed.get(key, 0.)+metrics.get(key, 0.)
    return p, stage, oracle, elapsed


def split_screen(frame, y, fit, held, classes, device, path):
    if path.exists():
        return read_scores(path)
    a, b = frame.iloc[fit], frame.iloc[held]
    xfit, xval = {}, {}
    results, cost = {}, []
    for feature in FEATURES:
        start = time.perf_counter()
        mapper = FeatureMap(a).fit(a, feature, device)
        x, q = mapper.transform(a), mapper.transform(b)
        if feature in ("F0", "F4", "F2"):
            xfit[feature], xval[feature] = x, q
        name = f"LightGBM_{feature}"
        preprocess = time.perf_counter()-start
        results[name], measurement = probabilities("LightGBM", x, y[fit], q, device)
        cost.append(dict(model=name, preprocessing_seconds=preprocess, **measurement))
        # F2, F4 are explicit KNN combinations. One hot metadata remains a tree-only track.
        if feature in ("F2", "F4"):
            name = f"KNN_{feature}"
            results[name], measurement = probabilities("KNN", x, y[fit], q, device)
            cost.append(dict(model=name, preprocessing_seconds=preprocess, **measurement))
    x, q = xfit["F0"], xval["F0"]
    for name in HIERARCHY:
        key = f"Hierarchy_{name}"
        results[key], stage, oracle, metrics = hierarchy(name, x, y[fit], q, classes, device)
        results[f"_stage_{key}"], results[f"_oracle_{key}"] = stage, oracle
        cost.append(dict(model=key, **metrics))
    for balance in BALANCING:
        key = f"MLP_{balance}"
        results[key], metrics = probabilities("MLP", x, y[fit], q, device, {"method": balance})
        cost.append(dict(model=key, **metrics))
    key = "XGBoost_cost_sensitive"
    frequency = np.bincount(y[fit])
    weight = np.sqrt(frequency.max()/frequency).clip(max=5.)[y[fit]]
    results[key], metrics = probabilities("XGBoost", x, y[fit], q, device, weight=weight)
    cost.append(dict(model=key, **metrics))
    key = "BalancedRandomForest"
    results[key], metrics = probabilities(key, x, y[fit], q, device)
    cost.append(dict(model=key, **metrics))

    # Both temporal comparisons use the available-history subset in the same fold.
    support_fit = a["delta_norm"].notna().to_numpy()
    support_hold = b["delta_norm"].notna().to_numpy()
    if support_fit.any() and support_hold.any():
        for feature in ("F0", "time"):
            mapper = FeatureMap(a.loc[support_fit]).fit(a.loc[support_fit], feature, device)
            key = f"_time_{feature}"
            results[key], metrics = probabilities("LightGBM", mapper.transform(a.loc[support_fit]), y[fit][support_fit],
                                                  mapper.transform(b.loc[support_hold]), device)
            cost.append(dict(model=key, training_rows=int(support_fit.sum()), validation_rows=int(support_hold.sum()),
                             **metrics))
        results["_time_mask"] = support_hold
    write_scores(path, cost, **results)
    print(f"{path.stem} completed ({len(cost)} comparisons)", flush=True)
    return cost, results


def extend_outer(frame, y, classes, device, folder, outer):
    fit, held, planned = training_partitions(frame, outer, folder)
    inner, aux, costs = {}, {}, []
    temporal_mask = frame.iloc[fit]["delta_norm"].notna().to_numpy()
    for number in range(3):
        part = planned == number
        cost, score = split_screen(frame, y, fit[~part], fit[part], classes, device, folder / f"extended_o{outer}_i{number+1}.npz")
        costs.extend(dict(**row, fold=outer, inner_fold=number+1, level="inner") for row in cost)
        for name, value in score.items():
            if not name.startswith("_"):
                inner.setdefault(name, np.zeros((len(fit), len(classes)), dtype=np.float32))[part] = value
            elif name in ("_time_F0", "_time_time"):
                aux.setdefault(name, np.zeros((len(fit), len(classes)), dtype=np.float32))[part & temporal_mask] = value
    cost, outer_score = split_screen(frame, y, fit, held, classes, device, folder / f"extended_o{outer}_fixed.npz")
    costs.extend(dict(**row, fold=outer, inner_fold=None, level="outer") for row in cost)
    ranking = {name: rank(y[fit], p, classes) for name, p in inner.items()}
    save_csv(pd.DataFrame([dict(model=name, inner_macro_f1=f1, inner_transfer_ap=ap)
                          for name, (f1, ap) in ranking.items()]),
             folder, f"extended_inner_model_selection_o{outer}.csv")
    metrics, class_table, thresholds, stage_table, oracle_table = [], [], [], [], []
    best = max((name for name in ranking if "F7" not in name), key=ranking.get)
    main = {name:p for name,p in outer_score.items() if not name.startswith("_")}
    main["Nested_extended_F1"] = main[best]
    inner["Nested_extended_F1"] = inner[best]
    for name, score in main.items():
        row, detail, _ = classification_rows(y[held], score.argmax(axis=1), classes)
        metrics.append(dict(model=name, fold=outer, scope="full", selected_by_inner=best if name=="Nested_extended_F1" else name,
                            **row, transfer_ap=rank(y[held], score, classes)[1]))
        class_table.extend(detail.assign(model=name, fold=outer, scope="full").to_dict("records"))
        thresholds.extend(threshold_rows(outer, name, y[held], score, y[fit], inner[name], classes))
        if name.startswith("Hierarchy_"):
            coarse = coarse_labels(classes)
            right = outer_score[f"_stage_{name}"].argmax(axis=1) == coarse[y[held]]
            for label in range(4):
                idx = coarse[y[held]] == label
                stage_table.append(dict(model=name, fold=outer, stage=label, rows=int(idx.sum()),
                                        correct=int(right[idx].sum())))
            conditional = outer_score[f"_oracle_{name}"]
            for i, (normal, failed) in enumerate(((GRASP, GRASP_FAILURE), (TRANSFER, TRANSFER_FAILURE))):
                pos = classes.index(failed)
                condition = np.isin(y[held], [classes.index(normal), pos])
                truth = y[held][condition] == pos
                data = conditional[condition, i]
                oracle_table.append(dict(model=name, fold=outer, behavior=failed, stage_rows=int(condition.sum()),
                                         recall_at_half=float(((data > .5) & truth).sum()/truth.sum()),
                                         correctly_routed_failures=int((right[condition] & truth).sum()),
                                         failures=int(truth.sum()), **binary_scores(truth, data)))
    if "_time_mask" in outer_score:
        mask = outer_score["_time_mask"]
        for key in ("_time_F0", "_time_time"):
            p = outer_score[key]
            common_y = y[held][mask]
            row, detail, _ = classification_rows(common_y, p.argmax(axis=1), classes)
            metrics.append(dict(model=key, fold=outer, scope="history_subset", validation_rows=int(mask.sum()),
                                **row, transfer_ap=rank(common_y, p, classes)[1]))
            class_table.extend(detail.assign(model=key, fold=outer, scope="history_subset").to_dict("records"))
    write_scores(folder / f"extended_o{outer}_evaluation.npz", [], **main)
    for name, values in (("metrics",metrics), ("classes",class_table), ("thresholds",thresholds), ("resources",costs),
                         ("stage",stage_table), ("oracle",oracle_table)):
        save_csv(pd.DataFrame(values), folder, f"extended_o{outer}_{name}.csv")


def svm_pilot(frame, y, classes, folder):
    fit, held, _ = training_partitions(frame, 1, folder)
    rng = np.random.default_rng(42)
    subsets = []
    for rows, limit in ((fit, 8000), (held, 4000)):
        videos = frame["video_id"].iloc[rows].to_numpy()
        groups = rng.permutation(np.unique(videos))
        count = pd.Series(videos).value_counts().reindex(groups).to_numpy().cumsum()
        subsets.append(rows[np.isin(videos, groups[:np.searchsorted(count, limit)+1])])
    fit, held = subsets
    a, b = frame.iloc[fit], frame.iloc[held]
    transformer = FeatureMap(a).fit(a, "F0", None)
    x, q = transformer.transform(a), transformer.transform(b)
    assert not np.intersect1d(a["video_id"], b["video_id"]).size
    stamp = time.perf_counter()
    clf = SVC(C=1, kernel="rbf").fit(x, y[fit])
    trained = time.perf_counter()-stamp
    stamp = time.perf_counter()
    pred = clf.predict(q)
    svc_time = time.perf_counter()-stamp
    knn = NeighborModel(x, y[fit], "euclidean")
    other = knn.vote(knn.query(q, 15), 15).argmax(axis=1)
    rows = []
    for name, p in (("RBF_SVM", pred), ("KNN_same_subset", other)):
        row, _, _ = classification_rows(y[held], p, classes)
        rows.append(dict(model=name, train_rows=len(a), validation_rows=len(b),
                         fit_seconds=trained if name=="RBF_SVM" else None,
                         score_seconds=svc_time if name=="RBF_SVM" else None, **row))
    save_csv(pd.DataFrame(rows), folder, "rbf_svm_pilot.csv")


def pca_projection_supplement(frame, y, classes, device, folder, folds):
    rows = []
    for outer in folds:
        fit, held, _ = training_partitions(frame, outer, folder)
        a, b = frame.iloc[fit], frame.iloc[held]
        mapper = FeatureMap(a).fit(a, "F5_latent", device)
        score, timing = probabilities("LightGBM", mapper.transform(a), y[fit], mapper.transform(b), device)
        metrics, _, _ = classification_rows(y[held], score.argmax(1), classes)
        rows.append(dict(model="LightGBM_F5_latent", fold=outer, **metrics, **timing,
                         transfer_ap=rank(y[held], score, classes)[1]))
    save_csv(pd.DataFrame(rows), folder, "pca_latent_fixed_comparison.csv")


def run(folder, folds):
    start = time.perf_counter()
    frames, classes = load_data()
    frame = temporal_features(frames)
    y = pd.Index(classes).get_indexer(frame["behavior"])
    support = frame.assign(history=frame["delta_norm"].notna()).groupby(["fold", "behavior", "history"]).size()
    save_csv(support.rename("rows").reset_index(), folder, "time_feature_support.csv")
    association = frame.groupby(["behavior", "speed", "trajectory"], dropna=False).size()
    save_csv(association.rename("rows").reset_index(), folder, "metadata_condition_counts.csv")
    device, _, _ = cuda_device()
    for outer in folds:
        if not (folder / f"extended_o{outer}_metrics.csv").exists():
            extend_outer(frame, y, classes, device, folder, outer)
        aggregate(folder, "extended")
    if not (folder / "rbf_svm_pilot.csv").exists():
        svm_pilot(frame, y, classes, folder)
    if not (folder / "pca_latent_fixed_comparison.csv").exists():
        pca_projection_supplement(frame, y, classes, device, folder, folds)
    print(f"Extensions finished in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output, args.folds)
