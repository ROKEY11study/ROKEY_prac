"""Measure matched-rank reconstruction and calibrated posture anomaly scores."""

import time

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.cluster import DBSCAN
from sklearn.metrics import (auc, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.neighbors import NearestNeighbors

from autoencoder_practice import DIMS, load_ae, raw_values
from object_clustering import assign
from pca_practice import JOINTS, save_csv
from softmax_error_diagnostics import FAILURE_LABELS
from softmax_experiment import CHECK, SEEDS, TEST, TRAIN, TUNE
from matplotlib import pyplot as plt


class PCAOnDevice:
    def __init__(self, fitted, device):
        self.center = torch.as_tensor(fitted.mean_, dtype=torch.float32, device=device)
        self.basis = torch.as_tensor(fitted.components_, dtype=torch.float32, device=device)

    def __call__(self, values):
        return ((values - self.center) @ self.basis.T) @ self.basis + self.center


@torch.inference_mode()
def ae_latent(model, values):
    return torch.cat([model.encoder(batch) for batch in values.split(8192)]).cpu().numpy()


@torch.inference_mode()
def errors(model, values):
    return torch.cat([model(batch) - batch for batch in values.split(8192)]).cpu().numpy()


@torch.inference_mode()
def inference_time(model, values):
    times = []
    for n in (1, 1024):
        batch = values[:n]
        for _ in range(10):
            model(batch)
        torch.cuda.synchronize(values.device)
        measures = []
        for _ in range(30):
            start = time.perf_counter()
            model(batch)
            torch.cuda.synchronize(values.device)
            measures.append((time.perf_counter() - start) * 1000)
        times.append((len(batch), float(np.median(measures)), float(np.quantile(measures, .95))))
    return times


def error_ci(row_mse, videos):
    groups, indices = np.unique(videos, return_inverse=True)
    group_counts = np.bincount(indices, minlength=len(groups))
    group_error = np.bincount(indices, weights=row_mse, minlength=len(groups))
    rng = np.random.default_rng(SEEDS[0] + 73)
    values = []
    for _ in range(200):
        sample = rng.integers(len(groups), size=len(groups))
        values.append(group_error[sample].sum() / group_counts[sample].sum())
    return np.quantile(values, [.025, .975])


def evaluate_reconstruction(out, model_root, splits, pcas, encoders, device):
    rows, per_joint, timing = [], [], []
    pca_stages = pd.read_csv(model_root / "pca_training.csv")
    candidates = [(f"pca_d{int(row.latent)}", 42, int(row.latent), row.seconds, row.bytes,
                   PCAOnDevice(pcas[int(row.latent)], device), None) for row in pca_stages.itertuples()]
    for (name, seed), (net, saved) in encoders.items():
        label = saved.get("product")
        models_folder = out if label is not None else model_root
        filename = models_folder / "models" / f"{name}_s{seed}.pt"
        candidates.append((name, seed, saved["config"]["latent"], saved["summary"]["seconds"],
                           filename.stat().st_size, net, label))
    product_rows = []
    for name, seed, dim, elapsed, size, model, product in candidates:
        for split, (frame, values) in splits.items():
            if product is not None:
                mask = frame["product"].eq(product).to_numpy(copy=True)
                frame, values = frame.loc[mask], values[torch.as_tensor(mask, device=device)]
            delta = errors(model, values)
            square = delta ** 2
            absolute = np.abs(delta)
            row = dict(run=name, seed=seed, latent=dim, split=split, rows=len(frame), mse=float(square.mean()),
                       mae=float(absolute.mean()), coordinate_compression=6 / dim, model_bytes=size,
                       training_seconds=elapsed, product=product)
            if split in (CHECK, TEST):
                row["mse_ci_low"], row["mse_ci_high"] = error_ci(square.mean(axis=1), frame["video_id"])
            rows.append(row)
            per_joint.extend(dict(run=name, seed=seed, split=split, joint=joint, product=product,
                                  mse=mse, mae=mae) for joint, mse, mae in zip(JOINTS, square.mean(axis=0), absolute.mean(axis=0)))
            if split == CHECK:
                timing.extend(dict(run=name, seed=seed, split=split, batch=n, median_ms=median, p95_ms=p95)
                              for n, median, p95 in inference_time(model, values))
            if name == "base_d3":
                for scope, group in frame.assign(row_mse=square.mean(axis=1)).groupby("product"):
                    if scope in ("감시카메라", "마우스", "계란", "휴대용에어펌프", "헤어밴드"):
                        product_rows.append(dict(run=name, product=scope, seed=seed, split=split, rows=len(group), mse=group["row_mse"].mean()))
            if product is not None:
                product_rows.append(dict(run=name, product=product, seed=seed, split=split, rows=len(frame), mse=square.mean()))
    table = pd.DataFrame(rows)
    save_csv(table, out, "reconstruction_metrics.csv")
    save_csv(pd.DataFrame(per_joint), out, "joint_reconstruction_metrics.csv")
    save_csv(pd.DataFrame(timing), out, "reconstruction_cuda_timing.csv")
    save_csv(pd.DataFrame(product_rows), out, "global_vs_object_reconstruction.csv")
    subset = table.loc[table["run"].str.match(r"^(pca|base)_d[1-5]$")].copy()
    subset["method"] = subset["run"].str.split("_", n=1).str[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, split in zip(axes, (CHECK, TEST)):
        report = subset.loc[subset["split"].eq(split)].groupby(["latent", "method"])["mse"].mean().unstack()
        report.plot(marker="o", ax=ax)
        ax.set(xticks=list(DIMS), xlabel="Latent dimension", ylabel="Standardized MSE", title=split, yscale="log")
        ax.grid(alpha=.2)
    fig.savefig(out / "reconstruction_by_dimension.png", dpi=155)
    plt.close(fig)


def fit_anomaly_reference(out, raw, frozen):
    values = (raw - frozen["mean"]) / frozen["scale"]
    pc = (values - frozen["pca_center"]) @ frozen["pca"]
    idx = np.random.default_rng(SEEDS[0]).choice(len(pc), size=min(len(pc), 10000), replace=False)
    sample = pc[idx]
    distances = NearestNeighbors(n_neighbors=5).fit(sample).kneighbors(sample)[0][:, -1]
    eps = float(np.quantile(distances, .9))
    dbscan = DBSCAN(eps=eps, min_samples=5).fit(sample)
    joblib.dump(dict(dbscan=dbscan, training_frames=len(sample), eps=eps, frozen=frozen), out / "anomaly_reference.joblib", compress=3)
    return dbscan


def anomaly_scores(frame, values, frozen, dbscan, pcas, encoders):
    old = (raw_values(frame) - frozen["mean"]) / frozen["scale"]
    pc = (old - frozen["pca_center"]) @ frozen["pca"]
    cluster_distances = np.linalg.norm(old[:, None] - frozen["centers"], axis=2)
    delta = pc[:, None] - frozen["gmm_means"]
    quadratic = np.einsum("ncd,cde,nce->nc", delta, frozen["gmm_precision"], delta)
    negative_ll = -logsumexp(frozen["gmm_log_weights"] - 0.5 * (quadratic + frozen["gmm_logdet"] + pc.shape[1] * np.log(2 * np.pi)), axis=1)
    models = {("pca_d3", SEEDS[0]): PCAOnDevice(pcas[3], values.device)}
    for key, (net, _) in encoders.items():
        if key[0] in ("base_d3", "non_failure_d3", "optuna_selected"):
            models[key] = net
    scores = {("kmeans_distance", SEEDS[0]): cluster_distances.min(axis=1),
              ("dbscan_noise", SEEDS[0]): (assign(dbscan, pc) < 0).astype(float),
              ("gmm_negative_loglikelihood", SEEDS[0]): negative_ll}
    scores.update({key: np.square(errors(model, values)).mean(axis=1) for key, model in models.items()})
    return scores


def select_thresholds(out, frame, scores):
    truth = frame["behavior"].isin(FAILURE_LABELS).to_numpy()
    rows, thresholds = [], {}
    for (name, seed), score in scores.items():
        precision, recall, cutoffs = precision_recall_curve(truth, score)
        summation = precision[:-1] + recall[:-1]
        f1 = np.divide(2 * precision[:-1] * recall[:-1], summation, out=np.zeros_like(summation), where=summation > 0)
        best = np.flatnonzero(f1 == f1.max())[-1]
        thresholds[name, seed] = float(cutoffs[best])
        rows.append(dict(run=name, seed=seed, threshold=cutoffs[best], tune_f1=f1[best],
                         tune_precision=precision[best], tune_recall=recall[best], failure_rows=int(truth.sum())))
    save_csv(pd.DataFrame(rows), out, "anomaly_thresholds.csv")
    return thresholds


def evaluate_anomalies(out, splits, thresholds, score_sets):
    rows, distributions, candidates = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for split, (frame, _) in splits.items():
        scores = score_sets[split]
        truth = frame["behavior"].isin(FAILURE_LABELS).to_numpy()
        for (name, seed), score in scores.items():
            threshold = thresholds[name, seed]
            predicted = score >= threshold
            tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[False, True]).ravel()
            curve_precision, curve_recall, _ = precision_recall_curve(truth, score)
            rows.append(dict(run=name, seed=seed, split=split, threshold=threshold, frames=len(frame),
                             flagged=int(predicted.sum()), precision=tp / (tp + fp) if tp + fp else 0,
                             recall=tp / (tp + fn), f1=f1_score(truth, predicted),
                             pr_auc=auc(curve_recall, curve_precision), average_precision=average_precision_score(truth, score),
                             roc_auc=roc_auc_score(truth, score), false_positive_rate=fp / (fp + tn)))
            for label, mask in (("no_failure_label", ~truth), ("failure_label", truth),
                                *((label, frame["behavior"].eq(label).to_numpy()) for label in FAILURE_LABELS)):
                q1, med, q3 = np.quantile(score[mask], [.25, .5, .75])
                distributions.append(dict(run=name, seed=seed, split=split, label=label, rows=mask.sum(),
                                          q1=q1, median=med, q3=q3, flagged=predicted[mask].sum()))
            if split == CHECK and seed == SEEDS[0]:
                axes[0].plot(curve_recall, curve_precision, label=name)
                if name in ("pca_d3", "base_d3", "non_failure_d3", "optuna_selected"):
                    candidates.extend(frame.loc[predicted, ["source_file", "video_id", "product", "behavior"]]
                                      .assign(run=name, score=score[predicted]).to_dict("records"))
    check_scores = score_sets[CHECK]
    failed = splits[CHECK][0]["behavior"].isin(FAILURE_LABELS).to_numpy()
    charts = [check_scores[(name, SEEDS[0])][mask] for name in ("pca_d3", "base_d3", "non_failure_d3", "optuna_selected")
              for mask in (~failed, failed)]
    axes[1].boxplot(charts, showfliers=False, tick_labels=["PCA -", "PCA +", "AE -", "AE +", "AE nf -", "AE nf +", "Opt -", "Opt +"])
    axes[1].tick_params(axis="x", labelrotation=24)
    axes[1].set(title="Reconstruction error by label · Validation check", ylabel="MSE", yscale="log")
    axes[0].set(title="Failure-label proxy · Validation check", xlabel="Recall", ylabel="Precision")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(out / "anomaly_comparison.png", dpi=155)
    plt.close(fig)
    save_csv(pd.DataFrame(rows), out, "anomaly_metrics.csv")
    save_csv(pd.DataFrame(distributions), out, "anomaly_score_distributions.csv")
    save_csv(pd.DataFrame(candidates), out, "anomaly_candidates.csv")


def read_models(out, device):
    pcas = {d: joblib.load(out / "models" / f"pca_d{d}.joblib") for d in DIMS}
    encoders = {}
    for path in sorted((out / "models").glob("*.pt")):
        name, seed = path.stem.rsplit("_s", 1)
        encoders[name, int(seed)] = load_ae(path, device)
    return pcas, encoders
