"""Score analysis for the saved video-disjoint six-joint baseline."""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from scipy.spatial import cKDTree
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, auc, confusion_matrix, matthews_corrcoef, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from torch.utils.data import TensorDataset

import behavior_group_cv as cv
from pca_practice import JOINTS, save_csv
from softmax_error_diagnostics import configure_plots
from softmax_error_experiment import KNearest, build_model, fit_transforms, report_metrics, transform_data
from softmax_experiment import DeviceBatches, SEEDS, TRAIN, read_frames, read_manifest
from softmax_regression import cuda_device, train_model

TRANSFER = "상품 이송"
TRANSFER_FAILURE = "상품 이송 실패"
GRASP = "상품 파지"
GRASP_FAILURE = "파지 실패"
FPR_LIMITS = (.001, .005, .01, .02, .04, .05)
EDA = Path(__file__).resolve().parent
BASE = EDA / "behavior_group_cv_results"
INPUTS = (
    EDA / "training_results/frames.csv",
    EDA / "model_splits/split_manifest.csv",
    EDA / "object_clustering_results/validation_role_manifest.csv",
    BASE / "split_manifest.csv",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    frame = read_frames(INPUTS[0], read_manifest(EDA), (TRAIN,))
    assignment = pd.read_csv(INPUTS[-1])
    keys = ["source_file", "video_id", "behavior"]
    frame = frame.merge(assignment, on=keys, how="left", validate="1:1")
    if frame["fold"].isna().any() or frame.groupby("video_id")["fold"].nunique().max() != 1:
        raise ValueError("Saved outer folds are incomplete or overlap by video.")
    metadata = pd.read_csv(INPUTS[0], usecols=["source_file", "speed", "trajectory", "timestamp"])
    frame = frame.merge(metadata, on="source_file", how="left", validate="1:1")
    return frame, sorted(frame["behavior"].unique())


def fold_predictions(frame, classes, device, folder):
    result = {}
    for fold in sorted(frame["fold"].unique()):
        artifact = folder / f"baseline_fold_{fold}.npz"
        fit, held = frame["fold"].ne(fold), frame["fold"].eq(fold)
        if not artifact.exists():
            preprocess = fit_transforms(frame.loc[fit], None, ("raw",))
            train, validation = (transform_data(frame.loc[mask], preprocess, "raw", classes, "behavior", device)
                                 for mask in (fit, held))
            near = KNearest(train).neighbors(validation[0], cv.K)
            scores = {"KNN": F.one_hot(near, len(classes)).float().mean(dim=1).cpu().numpy()}
            stats = []
            for name, nonlinear in (("Softmax", False), ("MLP", True)):
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    model = build_model(len(JOINTS), len(classes), nonlinear).to(device)
                    batches = DeviceBatches(TensorDataset(*train), cv.BATCH, seed)
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    started = time.perf_counter()
                    train_model(model, batches, device, learning_rate=cv.LR, epochs=cv.EPOCHS, verbose=False)
                    torch.cuda.synchronize(device)
                    stats.append(dict(fold=int(fold), model=name, seed=seed, seconds=time.perf_counter()-started,
                                      peak_cuda_mib=torch.cuda.max_memory_allocated(device)/2**20))
                    model.eval()
                    with torch.inference_mode():
                        scores[f"{name}_{seed}"] = torch.cat([
                            model(x).softmax(dim=1).cpu() for x in validation[0].split(4096)
                        ]).numpy()
            temp = artifact.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **scores, _fit_log=np.array(json.dumps(stats)))
            temp.replace(artifact)
        with np.load(artifact) as values:
            for name in values.files:
                if name.startswith("_"):
                    continue
                score = result.setdefault(name, np.full((len(frame), len(classes)), np.nan, dtype=np.float32))
                score[held] = values[name]
        print(f"Baseline scores fold {fold} saved", flush=True)
    if any(not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.) for p in result.values()):
        raise ValueError("OOF scores contain missing values or invalid class probabilities.")
    return result


def binary_scores(truth, probability):
    precision, recall, _ = precision_recall_curve(truth, probability)
    fpr, tpr, _ = roc_curve(truth, probability, drop_intermediate=False)
    return dict(
        prevalence=float(truth.mean()), average_precision=average_precision_score(truth, probability),
        pr_auc_trapezoid=auc(recall, precision), roc_auc=roc_auc_score(truth, probability),
        brier=np.square(probability-truth).mean(),
        **{f"recall_at_fpr_{x:g}": tpr[fpr <= x].max(initial=0.) for x in FPR_LIMITS},
    )


def classification_rows(y, pred, classes):
    total, detail = report_metrics("", y, pred, classes)
    total.pop("model")
    total["mcc"] = matthews_corrcoef(y, pred)
    count = confusion_matrix(y, pred, labels=np.arange(len(classes)))
    tp = count.diagonal()
    fn = count.sum(axis=1)-tp
    fp = count.sum(axis=0)-tp
    tn = count.sum()-tp-fp-fn
    detail = detail.drop(columns="model").assign(
        specificity=tn/(tn+fp), fpr=fp/(fp+tn), fnr=fn/(fn+tp),
        f2=np.divide(5*tp, 5*tp+4*fn+fp, out=np.zeros(len(classes)), where=(5*tp+4*fn+fp)>0),
        mcc=[matthews_corrcoef(y == i, pred == i) for i in range(len(classes))],
    )
    total["macro_f2"] = detail["f2"].mean()
    for label in (GRASP_FAILURE, TRANSFER_FAILURE):
        total[f"recall_{label}"] = float(detail.loc[detail["class_name"].eq(label), "recall"].iloc[0])
    return total, detail, count


def error_audit(frame, classes, scores, folder):
    y = pd.Index(classes).get_indexer(frame["behavior"])
    t = classes.index(TRANSFER_FAILURE)
    g = classes.index(GRASP_FAILURE)
    normal = classes.index(TRANSFER)
    binary = np.isin(y, [normal, t])
    prior = pd.read_csv(BASE / "predictions.csv", usecols=["source_file", "KNN_None", "Softmax_42", "Softmax_43",
                                                          "MLP_42", "MLP_43"]).set_index("source_file")
    audit, summaries, details, matrices, objects, reliability = [], [], [], [], [], []
    configure_plots()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for name, p in scores.items():
        predicted = p.argmax(axis=1)
        column = "KNN_None" if name == "KNN" else name
        agreement = np.mean(np.asarray(classes)[predicted] == prior.loc[frame["source_file"], column].to_numpy())
        if agreement != 1.:
            raise ValueError(f"{name} does not reproduce the old hard predictions ({agreement:.8f}).")
        total, detail, count = classification_rows(y, predicted, classes)
        summaries.append(dict(model=name, **total))
        detail = detail.assign(model=name)
        for i, label in enumerate(classes):
            diag = binary_scores(y == i, p[:, i])
            detail.loc[i, list(diag)] = list(diag.values())
            for j, target in enumerate(classes):
                matrices.append(dict(model=name, actual=label, predicted=target, count=int(count[i, j])))
        details.extend(detail.to_dict("records"))
        for scope, mask, col in (
            ("six_class", np.ones(len(y), bool), p[:, t]),
            ("transfer_pair_from_six_class_scores", binary,
             np.divide(p[:, t], p[:, t]+p[:, normal], out=np.zeros(len(y)), where=(p[:, t]+p[:, normal])>0)),
        ):
            truth, score = y[mask] == t, col[mask]
            other = p[mask]
            second = (other > other[:, [t]]).sum(axis=1) == 1
            strict_second = second & ((other == other[:, [t]]).sum(axis=1) == 1)
            for is_failure in (False, True):
                s = score[truth == is_failure]
                audit.append(dict(model=name, scope=scope, actual_failure=is_failure, rows=len(s),
                                  zero_fraction=(s == 0).mean(), strict_second_fraction=strict_second[truth == is_failure].mean(),
                                  p50=np.median(s), p90=np.quantile(s, .9), p99=np.quantile(s, .99),
                                  maximum=s.max(), **binary_scores(truth, score)))
            if name in ("KNN", "MLP_42", "Softmax_42"):
                i = 0 if scope == "six_class" else 1
                precision, recall, _ = precision_recall_curve(truth, score)
                axes[i, 0].plot(recall, precision, label=name)
                fpr, tpr, _ = roc_curve(truth, score)
                axes[i, 1].plot(fpr, tpr, label=name)
                observed, expected = calibration_curve(truth, score, n_bins=10)
                axes[i, 2].plot(expected, observed, marker=".", label=name)
                reliability.extend(dict(model=name, scope=scope, mean_score=x, failure_rate=z)
                                   for x, z in zip(expected, observed))
        for product, idx in frame.groupby("product", dropna=False).indices.items():
            for label, i in ((TRANSFER_FAILURE, t), (GRASP_FAILURE, g)):
                relevant = idx[y[idx] == i]
                if len(relevant):
                    objects.append(dict(model=name, product=product, behavior=label, rows=len(relevant),
                                        hits=int((predicted[relevant] == i).sum()),
                                        mean_score=float(p[relevant, i].mean())))
    for i, scope in enumerate(("All six actions", "True transfer subset")):
        axes[i, 0].set(title=scope, xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
        axes[i, 1].set(title=scope, xlabel="False positive rate", ylabel="Recall", xlim=(0, .05), ylim=(0, 1))
        axes[i, 2].set(title=scope, xlabel="Mean score", ylabel="Observed fraction")
        axes[i, 2].plot([0, 1], [0, 1], ":", color="gray")
        for ax in axes[i]:
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.savefig(folder / "baseline_failure_curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, name in zip(axes, ("Softmax_42", "MLP_42", "KNN")):
        bins = np.linspace(0, 1, 31)
        for label, normal_label in ((t, TRANSFER_FAILURE), (normal, TRANSFER)):
            hist, _ = np.histogram(scores[name][y == label, t], bins=bins)
            ax.stairs(hist/hist.sum(), bins, label=normal_label)
        ax.set(xlabel="Transfer failure score", ylabel="Fraction", title=name, yscale="log")
        ax.legend(fontsize=8)
    fig.savefig(folder / "failure_score_distribution.png", dpi=150)
    plt.close(fig)
    for name, result in (("baseline_metrics", summaries), ("baseline_class_metrics", details),
                         ("baseline_confusions", matrices), ("failure_score_audit", audit),
                         ("failure_by_object", objects), ("failure_calibration", reliability)):
        save_csv(pd.DataFrame(result), folder, f"{name}.csv")


def posture_audit(frame, folder):
    y = frame["behavior"].to_numpy()
    values = frame[JOINTS].to_numpy()
    group, counts = np.unique(values, axis=0, return_inverse=True, return_counts=True)[1:]
    group = group.reshape(-1)
    conflicts = pd.DataFrame(dict(posture=group, behavior=y)).groupby("posture")["behavior"].nunique()
    rows = []
    for label, other in ((TRANSFER_FAILURE, TRANSFER), (GRASP_FAILURE, GRASP)):
        both = np.intersect1d(group[y == label], group[y == other])
        for fold in sorted(frame["fold"].unique()):
            fit = frame["fold"].ne(fold).to_numpy()
            held = ~fit & (y == label)
            scaler = fit_transforms(frame.loc[fit], None, ("raw",))["scaler"]
            z = scaler.transform(values)
            # Equal-sized reference sets expose overlap without favoring the larger class.
            a, b = np.flatnonzero(fit & (y == label)), np.flatnonzero(fit & (y == other))
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                b_sample = rng.choice(b, min(len(a), len(b)), replace=False)
                same, _ = cKDTree(z[a]).query(z[held])
                different, nearest = cKDTree(z[b_sample]).query(z[held])
                record = dict(behavior=label, fold=int(fold), seed=seed, rows=int(held.sum()),
                              exact_conflicting_rows=int(np.isin(group[held], both).sum()),
                              closer_to_normal=float((different < same).mean()),
                              distance_tie=float(np.isclose(different, same, atol=1e-12).mean()))
                absolute = np.abs(z[held]-z[b_sample[nearest]])
                for joint, median in zip(JOINTS, np.median(absolute, axis=0)):
                    record[f"{joint}_nearest_normal_median_abs_change"] = float(median)
                rows.append(record)
    save_csv(pd.DataFrame(rows), folder, "posture_overlap.csv")
    return dict(exact_cross_label_postures=int((conflicts>1).sum()),
                exact_cross_label_rows=int(counts[conflicts.to_numpy()>1].sum()))


def run(folder):
    start = time.perf_counter()
    begin = datetime.now().astimezone()
    folder.mkdir(parents=True, exist_ok=True)
    provenance = {str(p.relative_to(EDA)): digest(p) for p in INPUTS}
    prior = folder / "input_hashes.json"
    if prior.exists() and json.loads(prior.read_text()) != provenance:
        raise ValueError("Input revision changed. Use a new output folder.")
    prior.write_text(json.dumps(provenance, indent=2)+"\n")
    device, driver, gpu = cuda_device()
    frame, classes = load_data()
    scores = fold_predictions(frame, classes, device, folder)
    error_audit(frame, classes, scores, folder)
    overlap = posture_audit(frame, folder)
    stats = []
    for fold in sorted(frame["fold"].unique()):
        with np.load(folder / f"baseline_fold_{fold}.npz") as values:
            stats.extend(json.loads(values["_fit_log"].item()))
    save_csv(pd.DataFrame(stats), folder, "baseline_fit_log.csv")
    (folder / "baseline_run.json").write_text(json.dumps(dict(
        started=begin.isoformat(), finished=datetime.now().astimezone().isoformat(),
        seconds=time.perf_counter()-start, phase="grouped baseline score audit",
        budget_hours=6, gpu=gpu.name, driver=driver, torch=torch.__version__, cuda=torch.version.cuda,
        classes=classes, hard_prediction_agreement=1., **overlap,
    ), ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
