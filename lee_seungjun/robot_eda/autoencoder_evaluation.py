"""Lock latent-space experiments on Validation tune and evaluate the held-out splits."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from autoencoder_clusters import evaluate_clusters, fit_object_clusters, plot_latent_spaces
from autoencoder_practice import BASE, development, load_ae, raw_values, save_fit, standard_values
from autoencoder_scoring import (ae_latent, anomaly_scores, evaluate_anomalies, evaluate_reconstruction,
                                 fit_anomaly_reference, read_models, select_thresholds)
from object_clustering import OBJECTS
from pca_practice import JOINTS, save_csv
from softmax_error_diagnostics import FAILURE_LABELS, configure_plots
from softmax_error_experiment import (build_model, feature_columns, predictions, read_cluster_features,
                                      report_metrics, train_net)
from softmax_experiment import CHECK, SEEDS, TEST, TRAIN, TUNE, benchmark, bootstrap_metrics, model_state, read_frames
from softmax_regression import cuda_device
from matplotlib import pyplot as plt


FEATURES = {
    "raw": ("raw",), "pca3": ("pca3",), "ae3": ("ae3",), "raw_ae3": ("raw", "ae3"),
    "raw_gmm": ("raw", "gmm"), "raw_gmm_ae3": ("raw", "gmm", "ae3"),
    "raw_optuna": ("raw", "tuned"), "raw_matched_pca": ("raw", "matched_pca"),
}


def arrays_for(frame, values, pcas, encoders, scaler, frozen, seed):
    raw = values.cpu().numpy()
    optimized, stored = encoders["optuna_selected", seed]
    dimension = stored["config"]["latent"]
    return dict(raw=raw, pca3=pcas[3].transform(raw),
                ae2=ae_latent(encoders["base_d2", seed][0], values),
                ae3=ae_latent(encoders["base_d3", seed][0], values),
                gmm=feature_columns(frame, {"scaler": scaler, "clusters": frozen}, "gmm_probability")[:, len(JOINTS):],
                tuned=ae_latent(optimized, values), matched_pca=pcas[dimension].transform(raw))


def concatenate(prepared, name):
    return np.column_stack([prepared[feature] for feature in FEATURES[name]])


def target_data(values, frame, classes, scale, device):
    labels = pd.Index(classes).get_indexer(frame["behavior"])
    if (labels < 0).any():
        raise ValueError("Unseen work-behavior label in evaluation split")
    x = torch.as_tensor(scale.transform(values), dtype=torch.float32, device=device)
    return x, torch.as_tensor(labels, device=device)


def train_behavior(out, train, tune, arrays, device):
    classes = sorted(train["behavior"].unique())
    results, histories = [], []
    saved = {}
    for name in FEATURES:
        for seed in SEEDS:
            features_train = concatenate(arrays[seed, TRAIN], name)
            features_tune = concatenate(arrays[seed, TUNE], name)
            scale = StandardScaler().fit(features_train)
            train_data, tune_data = (target_data(v, f, classes, scale, device)
                                     for v, f in ((features_train, train), (features_tune, tune)))
            model, history, stats = train_net(train_data, tune_data, classes, seed, nonlinear=True)
            predicted, _ = predictions(model, tune_data, False)
            metrics, _ = report_metrics(name, tune_data[1].cpu().numpy(), predicted, classes)
            summary = dict(**metrics, **stats, seed=seed, dimensions=features_train.shape[1])
            path = out / "models" / f"behavior_{name}_s{seed}.pt"
            torch.save(dict(weights=model_state(model), seed=seed, classes=classes, feature=name,
                            dimension=features_train.shape[1], mean=scale.mean_.tolist(), scale=scale.scale_.tolist()), path)
            joblib.dump(scale, path.with_suffix(".joblib"))
            summary["model_bytes"] = path.stat().st_size
            results.append(summary)
            histories.append(history.assign(model=name, seed=seed))
            saved[name, seed] = scale, path
            print(f"classification {name} seed={seed}: tune macro F1={metrics['macro_f1']:.4f}", flush=True)
    table = pd.DataFrame(results)
    ranking = table.groupby("model")["macro_f1"].mean().sort_values(ascending=False)
    save_csv(table, out, "classifier_tune_metrics.csv")
    save_csv(ranking.rename("tune_macro_f1").reset_index(), out, "classifier_tune_ranking.csv")
    save_csv(pd.concat(histories, ignore_index=True), out, "classifier_epoch_history.csv")
    return classes, saved


def evaluate_behavior(out, eda, splits, arrays, classes, saved, device):
    rows, per_class, confusion, latency = [], [], [], []
    for (name, seed), (scale, path) in saved.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(checkpoint["dimension"], len(classes), True).to(device)
        model.load_state_dict(checkpoint["weights"])
        for role in (CHECK, TEST):
            frame, _ = splits[role]
            data = target_data(concatenate(arrays[seed, role], name), frame, classes, scale, device)
            predicted, _ = predictions(model, data, False)
            actual = data[1].cpu().numpy()
            stats, detail = report_metrics(name, actual, predicted, classes)
            stats.update(bootstrap_metrics(actual, predicted, frame["video_id"], len(classes)))
            rows.append(dict(**stats, seed=seed, split=role, rows=len(frame), exploratory_test=role == TEST))
            per_class.append(detail.assign(seed=seed, split=role))
            matrix = confusion_matrix(actual, predicted, labels=np.arange(len(classes)))
            confusion.extend(dict(model=name, seed=seed, split=role, actual=classes[i], predicted=classes[j], rows=count)
                             for (i,j), count in np.ndenumerate(matrix))
            if role == CHECK:
                latency.extend(dict(model=name, seed=seed, **result) for result in benchmark(model, data[0], device))
    scores = pd.DataFrame(rows)
    save_csv(scores, out, "classifier_holdout_metrics.csv")
    save_csv(pd.concat(per_class, ignore_index=True), out, "classifier_per_class.csv")
    save_csv(pd.DataFrame(confusion), out, "classifier_confusion.csv")
    save_csv(pd.DataFrame(latency), out, "classifier_cuda_timing.csv")
    fields = ["split", "model", "accuracy", "macro_f1", "failure_recall", "failure_precision", "false_alarm_rate"]
    means = scores[fields].groupby(["split", "model"]).mean().reset_index()
    reference = pd.read_csv(eda / "softmax_error_experiment_results/behavior/metrics_seed_mean.csv")
    combination = pd.read_csv(eda / "softmax_error_experiment_results/behavior_combination/metrics_seed_mean.csv")
    historical = pd.concat([reference.loc[reference["model"].isin(["softmax_frozen", "knn"])],
                            combination.loc[combination["model"].eq("mlp_gmm_probability")]])[fields]
    scores = pd.concat([means.assign(source="this_run"), historical.assign(source="previous_run")], ignore_index=True)
    save_csv(scores, out, "classifier_comparison.csv")
    chart = scores.pivot(index="model", columns="split", values="macro_f1")
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    chart.plot.bar(rot=28, ax=ax)
    ax.set(title="Work-behavior classification · macro F1", ylabel="Macro F1", xlabel="")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "classifier_comparison.png", dpi=150)
    plt.close(fig)


def fit_independent_objects(out, train_frame, tune_frame, train, tune, device):
    history, records, encoders = [], [], {}
    for product, slug in OBJECTS.items():
        train_mask = train_frame["product"].eq(product).to_numpy(copy=True)
        tune_mask = tune_frame["product"].eq(product).to_numpy(copy=True)
        if train_mask.sum() < 512 or tune_mask.sum() < 20:
            continue
        for seed in SEEDS:
            name = f"object_{slug}_d3"
            m, h = save_fit(out, name, train[torch.as_tensor(train_mask, device=device)],
                            tune[torch.as_tensor(tune_mask, device=device)],
                            {**BASE, "latent": 3, "batch_size": 64, "epochs": 40}, seed)
            path = out / m["file"]
            model, checkpoint = load_ae(path, device)
            checkpoint["product"] = product
            checkpoint["scaler_anchor"] = "experiment_root"
            torch.save(checkpoint, path)
            m["bytes"] = path.stat().st_size
            m["product"] = product
            m["training_rows"] = int(train_mask.sum())
            m["tune_rows"] = int(tune_mask.sum())
            m["batch_size"] = 64
            records.append(m)
            history.append(h)
            encoders[name, seed] = model, checkpoint
    save_csv(pd.DataFrame(records), out, "object_autoencoder_training.csv")
    if history:
        save_csv(pd.concat(history, ignore_index=True), out, "object_autoencoder_history.csv")
    return encoders


def run(eda, root):
    if not (root / "optuna/best_parameters.json").is_file():
        raise FileNotFoundError("Complete base and Optuna reconstruction stages first.")
    start = time.perf_counter()
    out = root / "evaluation"
    (out / "models").mkdir(exist_ok=False, parents=True)
    configure_plots()
    device, _, gpu = cuda_device()
    manifest, train, tune, check = development(eda)
    scaler = joblib.load(root / "scaler.joblib")
    frozen = read_cluster_features(eda)
    pcas, encoders = read_models(root, device)
    splits = {role: (frame, standard_values(frame, scaler, device))
              for role, frame in ((TRAIN, train), (TUNE, tune), (CHECK, check))}
    train_z, tune_z = splits[TRAIN][1], splits[TUNE][1]
    arrays = {(seed, role): arrays_for(frame, values, pcas, encoders, scaler, frozen, seed)
              for seed in SEEDS for role, (frame, values) in splits.items() if role != CHECK}
    object_models = fit_independent_objects(out, train, tune, train_z, tune_z, device)
    cluster_models = fit_object_clusters(out, train, tune, arrays[SEEDS[0], TRAIN], arrays[SEEDS[0], TUNE])
    dbscan = fit_anomaly_reference(out, raw_values(train), frozen)
    tune_scores = anomaly_scores(tune, tune_z, frozen, dbscan, pcas, encoders)
    thresholds = select_thresholds(out, tune, tune_scores)
    classes, classifiers = train_behavior(out, train, tune, arrays, device)

    # The Test rows are fetched after the models and anomaly thresholds are locked.
    test = read_frames(eda / "results/frames.csv", manifest, (TEST,))
    splits[TEST] = test, standard_values(test, scaler, device)
    for role in (CHECK, TEST):
        frame, values = splits[role]
        for seed in SEEDS:
            arrays[seed, role] = arrays_for(frame, values, pcas, encoders, scaler, frozen, seed)
    cluster_splits = {role: (frame, arrays[SEEDS[0], role]) for role, (frame, _) in splits.items()}
    evaluate_clusters(out, cluster_models, cluster_splits)
    plot_latent_spaces(out, train, arrays[SEEDS[0], TRAIN], cluster_models, FAILURE_LABELS)
    anomaly_splits = {role: splits[role] for role in (TUNE, CHECK, TEST)}
    scores = {TUNE: tune_scores}
    for role in (CHECK, TEST):
        scores[role] = anomaly_scores(*splits[role], frozen, dbscan, pcas, encoders)
    evaluate_anomalies(out, anomaly_splits, thresholds, scores)
    evaluate_behavior(out, eda, splits, arrays, classes, classifiers, device)

    evaluate_reconstruction(out, root, splits, pcas, {**encoders, **object_models}, device)
    info = dict(seconds=time.perf_counter()-start, gpu=gpu.name, device=str(device), torch=str(torch.__version__),
                cuda=torch.version.cuda, test="exploratory reuse after model and threshold selection",
                validation_check="used in prior experiments", seeds=SEEDS,
                anomaly_target="failure-labeled frame; not verified physical anomaly", latent_clustering_dimension=3,
                classifier_grid="fixed MLP; feature sets ranked on Validation tune Macro F1")
    (out / "run_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, args.output)
