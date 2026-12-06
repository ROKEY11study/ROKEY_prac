"""Controlled follow-ups to the frozen six-joint Softmax experiment."""

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from pca_practice import JOINTS, PCS, save_csv
from softmax_error_diagnostics import FAILURE_LABELS, PAIRS, configure_plots, development_frames
from softmax_experiment import CHECK, SEEDS, TEST, TRAIN, TUNE, model_state, read_frames
from softmax_regression import cuda_device, metrics_for
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


FEATURES = ("raw", "polynomial", "joint_differences", "pca4", "kmeans_distance", "gmm_probability")
BALANCING = ("weighted_ce", "random_oversampling", "random_undersampling", "weighted_random_sampler")
FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
THRESHOLDS = (.05, .10, .20, .30, .40, .50, .60, .70)
EPOCHS = 30
K_VALUES = (1, 5, 15)


def read_cluster_features(eda):
    scaler = pd.read_csv(eda / "pca_results/scaler.csv", index_col="joint").loc[JOINTS]
    components = pd.read_csv(eda / "pca_results/components.csv", index_col="joint").loc[JOINTS, PCS[:4]]
    centers = pd.read_csv(eda / "kmeans_results/standardized_6d_centers.csv").sort_values("cluster")
    means = pd.read_csv(eda / "gmm_results/gmm_means_weights.csv").sort_values("cluster")
    covariance = pd.read_csv(eda / "gmm_results/gmm_covariances.csv").set_index(["cluster", "row_feature"])
    covariances = np.stack([covariance.loc[int(i)].loc[PCS[:4], PCS[:4]].to_numpy() for i in means["cluster"]])
    return dict(mean=scaler["mean"].to_numpy(), scale=scaler["scale"].to_numpy(),
                pca_center=scaler["pca_center"].to_numpy(), pca=components.to_numpy(),
                centers=centers[JOINTS].to_numpy(), gmm_means=means[PCS[:4]].to_numpy(),
                gmm_log_weights=np.log(means["weight"].to_numpy()),
                gmm_precision=np.linalg.inv(covariances), gmm_logdet=np.linalg.slogdet(covariances)[1])


def feature_columns(frame, transform, name):
    raw = frame[JOINTS].to_numpy(dtype=float)
    z = transform["scaler"].transform(raw)
    if name == "raw":
        return z
    if name == "polynomial":
        i, j = np.triu_indices(len(JOINTS))
        return np.column_stack((z, z[:, i] * z[:, j]))
    if name == "joint_differences":
        # 차이는 원본 기록 단위에서 계산해 독립 표준화한다.
        delta = [raw[:, i] - raw[:, j] for i, j in combinations(range(len(JOINTS)), 2)]
        return np.column_stack((z, *delta))
    if name == "object_class":
        values = frame[["product"]].fillna("(missing)")
        return np.column_stack((z, transform["object_encoder"].transform(values)))

    frozen = transform["clusters"]
    old_z = (raw - frozen["mean"]) / frozen["scale"]
    pc = (old_z - frozen["pca_center"]) @ frozen["pca"]
    if name == "pca4":
        return pc
    if name == "kmeans_distance":
        distances = np.linalg.norm(old_z[:, None, :] - frozen["centers"], axis=2)
        return np.column_stack((z, distances))
    if name == "gmm_probability":
        delta = pc[:, None, :] - frozen["gmm_means"]
        quadratic = np.einsum("ncd,cde,nce->nc", delta, frozen["gmm_precision"], delta)
        log_density = frozen["gmm_log_weights"] - 0.5 * (quadratic + frozen["gmm_logdet"])
        return np.column_stack((z, softmax(log_density, axis=1)))
    raise ValueError(f"Unknown feature set: {name}")


def transform_data(frame, transform, name, classes, target, device):
    features = feature_columns(frame, transform, name)
    if name in transform["output_scalers"]:
        features = transform["output_scalers"][name].transform(features)
    labels = pd.Index(classes).get_indexer(frame[target])
    if (labels < 0).any():
        raise ValueError(f"Evaluation label not present in training vocabulary: {target}")
    return (torch.as_tensor(features.astype(np.float32), device=device),
            torch.as_tensor(labels, device=device))


def fit_transforms(train, clusters, names):
    result = dict(scaler=StandardScaler().fit(train[JOINTS].to_numpy(dtype=float)), clusters=clusters,
                  output_scalers={})
    if "object_class" in names:
        result["object_encoder"] = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                 dtype=np.float32).fit(train[["product"]].fillna("(missing)"))
    for name in names:
        if name not in ("raw", "object_class"):
            result["output_scalers"][name] = StandardScaler().fit(feature_columns(train, result, name))
    return result


def build_model(n_inputs, n_classes, nonlinear):
    outputs = 1 if n_classes == 2 else n_classes
    if nonlinear:
        return nn.Sequential(nn.Linear(n_inputs, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, outputs))
    return nn.Linear(n_inputs, outputs)


def loss_per_row(logits, target, binary):
    if binary:
        return F.binary_cross_entropy_with_logits(logits[:, 0], target.float(), reduction="none")
    return F.cross_entropy(logits, target, reduction="none")


def sample_plan(labels, method, seed):
    counts = torch.bincount(labels)
    indices = torch.arange(len(labels), device=labels.device)
    fixed = indices
    probabilities = None
    weights = None
    rng = np.random.default_rng(seed)
    if method in ("random_oversampling", "random_undersampling"):
        over = method == "random_oversampling"
        target = int((counts.max() if over else counts.min()).item())
        groups = [np.flatnonzero(labels.cpu().numpy() == label) for label in range(len(counts))]
        selected = [np.concatenate((group, rng.choice(group, target - len(group), replace=True))) if over
                    else rng.choice(group, target, replace=False) for group in groups]
        fixed = torch.as_tensor(np.concatenate(selected), device=labels.device)
    if method == "weighted_random_sampler":
        probabilities = counts.float().reciprocal()[labels]
    if method == "weighted_ce":
        weights = len(labels) / (len(counts) * counts.float())
    return fixed, probabilities, weights


@torch.inference_mode()
def predictions(model, dataset, binary):
    model.eval()
    inputs, target = dataset
    losses = torch.zeros((), device=inputs.device)
    outputs = []
    for x, y in zip(inputs.split(4096), target.split(4096)):
        logits = model(x)
        losses += loss_per_row(logits, y, binary).sum()
        outputs.append(torch.sigmoid(logits[:, 0]) if binary else logits.argmax(dim=1))
    return torch.cat(outputs).cpu().numpy(), losses.item() / len(target)


def hard_labels(values, binary, threshold=.5):
    return (values >= threshold).astype(np.int64) if binary else values


def report_metrics(model, truth, predicted, classes):
    metrics, detail = metrics_for(model, truth, predicted, classes)
    supported = detail["support"].gt(0)
    metrics["balanced_accuracy"] = detail.loc[supported, "recall"].mean()
    failures = [i for i, label in enumerate(classes) if label in FAILURE_LABELS]
    if failures:
        actual, assigned = np.isin(truth, failures), np.isin(predicted, failures)
        hits = (actual & assigned).sum()
        metrics.update(failure_recall=hits / actual.sum(),
                       failure_precision=hits / assigned.sum() if assigned.any() else 0.0,
                       false_alarm_rate=(~actual & assigned).sum() / (~actual).sum())
    return metrics, detail.rename(columns={"behavior": "class_name"})


def train_net(train, tune, classes, seed, *, nonlinear=False, method="none", batch=2048, lr=.001):
    x, y = train
    binary = len(classes) == 2
    torch.manual_seed(seed)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    model = build_model(x.shape[1], len(classes), nonlinear).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    fixed, probabilities, weights = sample_plan(y, method, seed)
    history = []
    torch.cuda.synchronize(x.device)
    torch.cuda.reset_peak_memory_stats(x.device)
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        if probabilities is None:
            order = fixed[torch.randperm(len(fixed), device=x.device, generator=generator)]
        else:
            order = torch.multinomial(probabilities, len(y), replacement=True, generator=generator)
        for indices in order.split(batch):
            target = y[indices]
            optimizer.zero_grad(set_to_none=True)
            losses = loss_per_row(model(x[indices]), target, binary)
            if weights is None:
                objective = losses.mean()
            else:
                batch_weights = weights[target]
                objective = (losses * batch_weights).sum() / batch_weights.sum()
            objective.backward()
            optimizer.step()
        val_result, val_loss = predictions(model, tune, binary)
        train_result, train_loss = predictions(model, train, binary)
        train_error = np.mean(hard_labels(train_result, binary) != y.cpu().numpy())
        tune_error = np.mean(hard_labels(val_result, binary) != tune[1].cpu().numpy())
        history.append((epoch, train_loss, val_loss, train_error, tune_error))
    elapsed = time.perf_counter() - started
    stats = dict(seconds=elapsed, peak_cuda_mib=torch.cuda.max_memory_allocated(x.device) / 2**20,
                 samples_per_epoch=len(fixed), optimizer_steps=EPOCHS * ((len(fixed) + batch - 1) // batch))
    curve = pd.DataFrame(history, columns=["epoch", "training_loss", "validation_loss", "training_error", "validation_error"])
    return model, curve, stats


class KNearest:
    """Exact GPU k-NN with small query batches to bound the distance matrix."""

    def __init__(self, training):
        self.features, self.labels = training
        self.squared_norm = self.features.square().sum(dim=1)

    @torch.inference_mode()
    def neighbors(self, query, k):
        nearest = []
        for q in query.split(128):
            # The omitted ||q||² term is common to every reference for each query.
            distances = torch.addmm(self.squared_norm, q, self.features.T, beta=1, alpha=-2)
            nearest.append(self.labels[distances.topk(k, largest=False, sorted=True).indices])
        return torch.cat(nearest)

    @staticmethod
    def vote(nearest, n_classes, k):
        classes = nearest[:, :k]
        counts = torch.zeros((len(classes), n_classes), device=classes.device)
        counts.scatter_add_(1, classes, torch.ones_like(classes, dtype=counts.dtype))
        return counts.argmax(dim=1).cpu().numpy()


def choose_threshold(values, truth, classes):
    scores = [(threshold, report_metrics("candidate", truth, hard_labels(values, True, threshold), classes)[0])
              for threshold in THRESHOLDS]
    return max(scores, key=lambda item: (item[1]["macro_f1"], -abs(item[0] - .5)))[0], scores


def train_variant(name, feature, nonlinear, method, data, classes, out, lr, batch, seed):
    model, history, stats = train_net(*data, classes, seed, nonlinear=nonlinear,
                                      method=method, lr=lr, batch=batch)
    binary = len(classes) == 2
    tune_raw, _ = predictions(model, data[1], binary)
    tune_truth = data[1][1].cpu().numpy()
    threshold, threshold_scores = choose_threshold(tune_raw, tune_truth, classes) if binary else (.5, [])
    tune, _ = report_metrics(name, tune_truth, hard_labels(tune_raw, binary, threshold), classes)
    history = history.assign(model=name, seed=seed)
    stats.update(model=name, feature=feature, seed=seed, nonlinear=nonlinear, balancing=method,
                 learning_rate=lr, batch_size=batch, threshold=threshold, tune_macro_f1=tune["macro_f1"],
                 minimum_validation_loss_epoch=int(history.loc[history["validation_loss"].idxmin(), "epoch"]))
    checkpoint = out / f"{name}_seed{seed}.pt"
    torch.save(dict(weights=model_state(model), classes=classes, feature=feature, threshold=threshold,
                    nonlinear=nonlinear, input_size=data[0][0].shape[1], seed=seed), checkpoint)
    print(f"{out.name} {name} seed={seed} tune F1={tune['macro_f1']:.4f} ({stats['seconds']:.1f}s)", flush=True)
    return stats, history, [dict(model=name, seed=seed, threshold=t, **{k: v for k, v in row.items() if k != "model"})
                            for t, row in threshold_scores]


def task_data(frame, task):
    if task == "object":
        return frame.dropna(subset=["product"]), "product"
    if task == "behavior":
        return frame, "behavior"
    normal, failed = PAIRS[0 if task == "grasp_pair" else 1]
    return frame.loc[frame["behavior"].isin((normal, failed))], "behavior"


def fit_task(task, train, tune, clusters, out, device):
    train, target = task_data(train, task)
    tune, _ = task_data(tune, task)
    binary = task.endswith("_pair")
    classes = list(PAIRS[0 if task == "grasp_pair" else 1]) if binary else sorted(train[target].unique())
    names = ("raw",) if binary else FEATURES + (("object_class",) if task == "behavior" else ())
    transforms = fit_transforms(train, clusters, names)
    joblib.dump(transforms, out / "transformers.joblib", compress=3)
    raw = tuple(transform_data(frame, transforms, "raw", classes, target, device) for frame in (train, tune))
    lr, batch = (.005, 1024) if task == "object" else (.001, 2048)
    model_rows, learning, threshold_rows = [], [], []

    def run_pair(name, feature, nonlinear=False, method="none"):
        data = raw if feature == "raw" else tuple(
            transform_data(frame, transforms, feature, classes, target, device) for frame in (train, tune))
        for seed in SEEDS:
            stats, history, thresholds = train_variant(name, feature, nonlinear, method, data,
                                                        classes, out, lr, batch, seed)
            model_rows.append(stats)
            learning.append(history)
            threshold_rows.extend(thresholds)

    run_pair("logistic" if binary else "linear_raw", "raw")
    run_pair("mlp_raw", "raw", nonlinear=True)
    if not binary:
        for feature in names[1:]:
            run_pair(f"linear_{feature}", feature)

        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        nearest = KNearest(raw[0])
        neighbors = nearest.neighbors(raw[1][0], max(K_VALUES))
        truth = raw[1][1].cpu().numpy()
        scores = [report_metrics(str(k), truth, nearest.vote(neighbors, len(classes), k), classes)[0] for k in K_VALUES]
        selected = int(max(scores, key=lambda m: (m["macro_f1"], -int(m["model"])))["model"])
        torch.save(dict(training_features=nearest.features.cpu(), training_labels=nearest.labels.cpu(),
                        k=selected, classes=classes), out / "knn.pt")
        save_csv(pd.DataFrame(scores).rename(columns={"model": "k"}), out, "knn_tune.csv")
        model_rows.append(dict(model="knn", feature="raw", seed=SEEDS[0], threshold=.5,
                               seconds=time.perf_counter() - started, peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                               tune_macro_f1=max(row["macro_f1"] for row in scores)))

    if task == "behavior":
        for method in BALANCING:
            run_pair(method, "raw", method=method)
        means = pd.DataFrame(model_rows).groupby("model")["tune_macro_f1"].mean()
        feature = max(names[1:], key=lambda item: means[f"linear_{item}"])
        balance = max(BALANCING, key=lambda item: means[item])
        if min(means[f"linear_{feature}"], means[balance]) > means["linear_raw"]:
            run_pair("combined_linear", feature, method=balance)
            print(f"behavior combined: {feature} + {balance} (selected on Validation tune)", flush=True)

    save_csv(pd.DataFrame(model_rows), out, "locked_models.csv")
    save_csv(pd.concat(learning, ignore_index=True), out, "epoch_history.csv")
    if threshold_rows:
        save_csv(pd.DataFrame(threshold_rows), out, "binary_threshold_search.csv")
    (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    return target, classes, transforms, model_rows


def data_size_curve(task, train, tune, classes, out, device):
    train, target = task_data(train, task)
    tune, _ = task_data(tune, task)
    lr, batch = (.005, 1024) if task == "object" else (.001, 2048)
    videos = train["video_id"].unique()
    rows = []
    for seed in SEEDS:
        ordering = np.random.default_rng(seed).permutation(videos)
        for fraction in FRACTIONS:
            count = round(len(videos) * fraction)
            sample = train.loc[train["video_id"].isin(ordering[:count])]
            transform = fit_transforms(sample, None, ("raw",))
            data = tuple(transform_data(frame, transform, "raw", classes, target, device) for frame in (sample, tune))
            model, history, timing = train_net(*data, classes, seed, lr=lr, batch=batch)
            metrics = [report_metrics("linear", pair[1].cpu().numpy(), predictions(model, pair, False)[0], classes)[0]
                       for pair in data]
            last = history.iloc[-1]
            rows.append(dict(fraction=fraction, training_videos=count, training_frames=len(sample),
                             represented_classes=sample[target].nunique(), seed=seed,
                             training_macro_f1=metrics[0]["macro_f1"], validation_macro_f1=metrics[1]["macro_f1"],
                             error_gap=last["validation_error"] - last["training_error"],
                             **last.to_dict(), **timing))
            print(f"{task} curve {fraction:.0%} seed={seed}: tune error={last['validation_error']:.4f}", flush=True)
    curve = pd.DataFrame(rows)
    save_csv(curve, out, "training_size_curve.csv")
    means = curve.groupby("fraction").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    for ax, metric in zip(axes, ("loss", "error", "macro_f1")):
        for split in ("training", "validation"):
            ax.plot(means["training_frames"], means[f"{split}_{metric}"], "o-", label=split)
        ax.set(xlabel="Training frames (video-group subsets)", ylabel=metric, title=task)
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.savefig(out / "training_size_curve.png", dpi=150)
    plt.close(fig)


def plot_epoch_history(out):
    history = pd.read_csv(out / "epoch_history.csv")
    control = "logistic" if "logistic" in set(history["model"]) else "linear_raw"
    chosen = [control, "mlp_raw"]
    if "weighted_ce" in set(history["model"]):
        chosen.append("weighted_ce")
    fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 3.3 * len(chosen)), layout="constrained")
    for pair, name in zip(axes, chosen):
        selected = history.loc[history["model"].eq(name)]
        means = selected.groupby("epoch").mean(numeric_only=True)
        for ax, metric in zip(pair, ("loss", "error")):
            ax.plot(means.index, means[f"training_{metric}"], label="Training", color="#286584")
            ax.plot(means.index, means[f"validation_{metric}"], label="Validation tune", color="#a95831")
            ax.set(title=name, xlabel="Epoch", ylabel=metric)
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.savefig(out / "epoch_loss_and_error.png", dpi=150)
    plt.close(fig)


def fit_feature_combination(task, train, tune, state, out, device):
    target, classes, transform, models = state
    scores = pd.DataFrame(models).groupby("model")["tune_macro_f1"].mean()
    variants = scores.loc[scores.index.str.startswith("linear_")].drop("linear_raw")
    best = variants.idxmax()
    if min(variants[best], scores["mlp_raw"]) <= scores["linear_raw"]:
        return None

    feature = best.removeprefix("linear_")
    out.mkdir(exist_ok=False)
    eligible = [task_data(frame, task)[0] for frame in (train, tune)]
    datasets = tuple(transform_data(frame, transform, feature, classes, target, device) for frame in eligible)
    lr, batch = (.005, 1024) if task == "object" else (.001, 2048)
    model_rows, histories = [], []
    for seed in SEEDS:
        row, history, _ = train_variant(f"mlp_{feature}", feature, True, "none", datasets, classes, out,
                                        lr, batch, seed)
        model_rows.append(row)
        histories.append(history)
    joblib.dump(transform, out / "transformers.joblib", compress=3)
    save_csv(pd.DataFrame(model_rows), out, "locked_models.csv")
    save_csv(pd.concat(histories, ignore_index=True), out, "epoch_history.csv")
    selection = dict(split=TUNE, baseline=float(scores["linear_raw"]), mlp_raw=float(scores["mlp_raw"]),
                     selected_feature=feature, selected_feature_linear=float(variants[best]))
    (out / "combination_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return target, classes, transform, model_rows


def plot_failure_tradeoff(out, means):
    labels = {"softmax_frozen": "Frozen Softmax", "weighted_ce": "Weighted cross-entropy",
              "random_oversampling": "Random oversampling", "random_undersampling": "Random undersampling",
              "weighted_random_sampler": "Weighted random sampler", "knn": "KNN", "logistic": "Logistic regression",
              "mlp_raw": "MLP · six joints", "mlp_gmm_probability": "MLP · joints + GMM",
              "combined_linear": "Softmax · combined"}
    heldout = (means.loc[means["split"].eq(CHECK) & means["model"].isin(labels)]
               .drop_duplicates("model"))
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for index, row in enumerate(heldout.itertuples()):
        ax.scatter(row.false_alarm_rate, row.failure_recall, s=60, label=labels[row.model],
                   marker=("o", "s", "^", "D", "P", "X", "v", ">", "<", "h")[index])
    ax.set(title="Validation check", xlabel="False alarm rate among non-failure frames",
           ylabel="Failure detection recall", xlim=(-.01, max(.10, heldout["false_alarm_rate"].max() + .045)),
           ylim=(-.02, min(1.06, max(.20, heldout["failure_recall"].max() + .07))))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=.25)
    fig.savefig(out / "failure_tradeoff.png", dpi=150)
    plt.close(fig)


def evaluate(task, development, test, task_state, out, eda, device):
    target, classes, transforms, models = task_state
    binary = len(classes) == 2
    data, details, matrices = [], [], []
    frozen_path = eda / "softmax_experiment_results" / task / "predictions.csv"
    frozen = pd.read_csv(frozen_path).set_index("source_file") if frozen_path.exists() else None
    for role, frame in ((CHECK, development), (TEST, test)):
        rows, _ = task_data(frame.loc[frame["role"].eq(role)], task)
        evaluation = {}
        truth = pd.Index(classes).get_indexer(rows[target])
        forecasts = []
        if frozen is not None:
            reference = frozen.loc[rows["source_file"]]
            if not reference["split"].eq(role).all() or not np.array_equal(reference["true_label"], rows[target]):
                raise ValueError("Frozen baseline predictions do not match the split and labels.")
            forecasts.append(("softmax_frozen", SEEDS[0], pd.Index(classes).get_indexer(reference["prediction_softmax_tuned"])))
        for config in models:
            name, feature, seed = config["model"], config["feature"], config["seed"]
            if feature not in evaluation:
                evaluation[feature] = transform_data(rows, transforms, feature, classes, target, device)
            inputs = evaluation[feature]
            if name == "knn":
                stored = torch.load(out / "knn.pt", weights_only=True, map_location=device)
                model = KNearest((stored["training_features"], stored["training_labels"]))
                neighbors = model.neighbors(inputs[0], stored["k"])
                forecast = model.vote(neighbors, len(classes), stored["k"])
            else:
                stored = torch.load(out / f"{name}_seed{seed}.pt", weights_only=True)
                model = build_model(stored["input_size"], len(classes), stored["nonlinear"]).to(device)
                model.load_state_dict(stored["weights"])
                forecast = hard_labels(predictions(model, inputs, binary)[0], binary, stored["threshold"])
            forecasts.append((name, seed, forecast))
        for name, seed, prediction in forecasts:
            stats, detail = report_metrics(name, truth, prediction, classes)
            data.append(dict(**stats, split=role, seed=seed, frames=len(rows), exploratory_test=role == TEST))
            details.append(detail.assign(split=role, seed=seed))
            matrix = confusion_matrix(truth, prediction, labels=np.arange(len(classes)))
            i, j = matrix.nonzero()
            matrices.extend(dict(model=name, split=role, seed=seed, actual=classes[a], predicted=classes[b], frames=matrix[a,b])
                            for a, b in zip(i, j))
    metrics = pd.DataFrame(data)
    save_csv(metrics, out, "metrics_by_seed.csv")
    save_csv(pd.concat(details, ignore_index=True), out, "per_class_metrics.csv")
    save_csv(pd.DataFrame(matrices), out, "confusion_counts.csv")
    measures = [column for column in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy",
                                      "failure_recall", "failure_precision", "false_alarm_rate") if column in metrics]
    means = metrics.groupby(["split", "model"], sort=False)[measures].mean().reset_index()
    save_csv(means, out, "metrics_seed_mean.csv")
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    compared = means.pivot(index="model", columns="split", values="macro_f1")
    compared.plot.bar(ax=ax, color=["#a95831", "#286584"], rot=28)
    ax.set(title=task, ylabel="Macro F1", xlabel="")
    ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)
    if "false_alarm_rate" in means:
        plot_failure_tradeoff(out, means)


def run(eda, out):
    started = time.perf_counter()
    device, driver, gpu = cuda_device()
    manifest, train, development = development_frames(eda)
    tune = development.loc[development["role"].eq(TUNE)]
    clusters = read_cluster_features(eda)
    configure_plots()
    out.mkdir(parents=True, exist_ok=False)
    states = {}
    for task in ("behavior", "object", "grasp_pair", "transfer_pair"):
        folder = out / task
        folder.mkdir()
        states[task] = fit_task(task, train, tune, clusters, folder, device)
        plot_epoch_history(folder)
    for task in ("behavior", "object"):
        data_size_curve(task, train, tune, states[task][1], out / task, device)
    combinations = {task: fit_feature_combination(task, train, tune, states[task], out / f"{task}_combination", device)
                    for task in ("behavior", "object")}
    test = read_frames(eda / "results/frames.csv", manifest, (TEST,))
    for task, state in states.items():
        evaluate(task, development, test, state, out / task, eda, device)
    for task, state in combinations.items():
        if state is not None:
            evaluate(task, development, test, state, out / f"{task}_combination", eda, device)
    if combinations["behavior"] is not None:
        metrics = [pd.read_csv(out / path / "metrics_seed_mean.csv") for path in ("behavior", "behavior_combination")]
        plot_failure_tradeoff(out / "behavior", pd.concat(metrics, ignore_index=True))
    record = dict(seeds=SEEDS, epochs=EPOCHS, gpu=gpu.name, nvidia_smi=driver,
                  torch=str(torch.__version__), cuda=torch.version.cuda, seconds=time.perf_counter() - started,
                  test="exploratory reuse; no selection", validation_check="reused from earlier experiments",
                  joint_unit="unverified; no angular conversion", paired_labels=PAIRS)
    (out / "run_summary.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, options.output)
