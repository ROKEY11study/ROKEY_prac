"""기존 영상 분할로 6축 자세의 객체 및 작업 행동 Softmax 분류를 비교한다."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import TensorDataset

from pca_practice import JOINTS, save_csv
from softmax_regression import (BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED, cuda_device,
                                metrics_for, predict, train_model)
from matplotlib import font_manager, pyplot as plt


TRAIN, TUNE, CHECK, TEST = "Training", "Validation tune", "Validation check", "Test"
KEYS = ["source_file", "video_id", "behavior"]
SEEDS = (SEED, SEED + 1)
BOOTSTRAPS = 300
BASELINE = dict(learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE, weight_decay=0.0,
                epochs=EPOCHS, optimizer_name="Adam")
TASKS = {"object": "product", "behavior": "behavior"}


def configurations():
    yield "default", BASELINE
    probes = {
        "learning_rate": (0.0003, 0.005), "batch_size": (512, 2048),
        "weight_decay": (0.0001, 0.001), "epochs": (15, 60),
        "optimizer_name": ("AdamW", "SGD"),
    }
    for name, values in probes.items():
        for value in values:
            yield f"{name}_{value}", {**BASELINE, name: value}
    yield "AdamW_with_decay", {**BASELINE, "optimizer_name": "AdamW", "weight_decay": 0.0001}
    yield "SGD_higher_lr", {**BASELINE, "optimizer_name": "SGD", "learning_rate": 0.05}


def read_manifest(eda):
    manifest = pd.read_csv(eda / "model_splits/split_manifest.csv")
    extra = pd.read_csv(eda / "object_clustering_results/validation_role_manifest.csv", usecols=[*KEYS, "role"])
    expected = manifest.loc[manifest["split"].eq("Validation"), KEYS]
    matching = expected.merge(extra, on=KEYS, how="outer", validate="1:1", indicator=True)
    if not matching["_merge"].eq("both").all() or set(extra["role"]) != {TUNE, CHECK}:
        raise ValueError("저장된 Validation 역할이 기존 분할과 일치하지 않습니다.")
    manifest = manifest.merge(extra, on=KEYS, how="left", validate="1:1")
    manifest["role"] = manifest["role"].fillna(manifest["split"])
    if manifest[[*KEYS, "role"]].isna().any().any() or manifest["source_file"].duplicated().any():
        raise ValueError("분할에 누락되거나 중복된 식별자가 있습니다.")
    if manifest.groupby("video_id")["role"].nunique().gt(1).any():
        raise ValueError("분할 간 동일 영상 ID가 있습니다.")
    return manifest


def read_frames(path, manifest, roles):
    keys = manifest.loc[manifest["role"].isin(roles)]
    frames = pd.read_csv(path, usecols=[*KEYS, "product", *JOINTS], dtype={joint: str for joint in JOINTS})
    rows = keys.merge(frames, on=KEYS, how="left", validate="1:1", indicator=True)
    if not rows["_merge"].eq("both").all():
        raise ValueError(f"EDA와 분할의 파일명·영상·행동이 다릅니다: {path}")
    rows[JOINTS] = rows[JOINTS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(rows[JOINTS].to_numpy(dtype=float)).all():
        raise ValueError(f"누락되거나 비유한 관절 값이 있습니다: {path}")
    return rows.drop(columns="_merge")


class DeviceBatches:
    """GPU에 적재한 작은 특성 표를 묶어 기존 학습/예측 루프에 전달한다."""

    def __init__(self, dataset, batch_size, seed=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator(device=dataset.tensors[0].device).manual_seed(seed)

    def __iter__(self):
        features, targets = self.dataset.tensors
        size = len(self.dataset)
        if self.generator is None:
            for start in range(0, size, self.batch_size):
                batch = slice(start, start + self.batch_size)
                yield features[batch], targets[batch]
        else:
            order = torch.randperm(size, device=features.device, generator=self.generator)
            for batch in order.split(self.batch_size):
                yield features[batch], targets[batch]


def make_dataset(rows, target, scaler, classes, device):
    encoded = pd.Index(classes).get_indexer(rows[target])
    features = scaler.transform(rows[JOINTS].to_numpy(dtype=float)).astype(np.float32)
    return TensorDataset(torch.as_tensor(features, device=device), torch.as_tensor(encoded, device=device))


def model_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def tune_models(train, tuning, classes, device):
    scores, histories, states = [], [], {}
    tune_batches = DeviceBatches(tuning, 4096)
    for name, params in configurations():
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = nn.Linear(len(JOINTS), len(classes)).to(device)
            batches = DeviceBatches(train, params["batch_size"], seed)
            train_args = {key: value for key, value in params.items() if key != "batch_size"}
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            history = train_model(model, batches, device, validation_loader=tune_batches,
                                  verbose=False, **train_args)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device) / 2**20
            _, predicted, truth = predict(model, tune_batches, device)
            metrics, _ = metrics_for(name, truth, predicted, classes)
            scores.append(dict(**metrics, **params, seed=seed, seconds=elapsed, peak_cuda_mib=peak,
                               validation_loss=history.iloc[-1]["validation_loss"]))
            histories.append(history.assign(model=name, seed=seed))
            states[name, seed] = model_state(model)
            print(f"{name} seed={seed}: tune macro F1={metrics['macro_f1']:.4f}, {elapsed:.2f}s", flush=True)
    results = pd.DataFrame(scores)
    ranked = (results.groupby("model", sort=False)
              .agg(tune_macro_f1=("macro_f1", "mean"), seed_f1_std=("macro_f1", "std"),
                   tune_loss=("validation_loss", "mean"), mean_fit_seconds=("seconds", "mean"))
              .sort_values(["tune_macro_f1", "tune_loss"], ascending=[False, True], kind="stable"))
    best = ranked.index[0]
    configs = dict(configurations())
    # 설정은 두 시드 평균으로 고르고, 저장·평가 시드는 설정과 독립적으로 고정한다.
    picks = {role: {"name": name, "params": configs[name], "state": states[name, SEED],
                    "fit_seconds": float(results.loc[(results.model == name) & (results.seed == SEED), "seconds"].iloc[0])}
             for role, name in (("softmax_default", "default"), ("softmax_tuned", best))}
    return picks, results, ranked, pd.concat(histories, ignore_index=True)


@torch.inference_mode()
def benchmark(model, features, device):
    model.eval()
    rows = []
    for size in (1, 1024):
        batch = features[:size]
        for _ in range(10):
            torch.softmax(model(batch), dim=1)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(40):
            start = time.perf_counter()
            torch.softmax(model(batch), dim=1)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
        rows.append(dict(batch_size=len(batch), median_ms=np.median(times), p95_ms=np.quantile(times, 0.95),
                         repeats=len(times), scope="CUDA resident linear+softmax; host sync included"))
    return rows


def bootstrap_metrics(truth, prediction, videos, n_classes):
    groups, indices = np.unique(videos, return_inverse=True)
    generator = np.random.default_rng(SEED + 200)
    paired = truth == prediction
    samples = []
    for _ in range(BOOTSTRAPS):
        sampled = generator.integers(len(groups), size=len(groups))
        weights = np.bincount(sampled, minlength=len(groups))[indices]
        true_counts = np.bincount(truth, weights=weights, minlength=n_classes)
        predicted_counts = np.bincount(prediction, weights=weights, minlength=n_classes)
        correct = np.bincount(truth[paired], weights=weights[paired], minlength=n_classes)
        denominator = true_counts + predicted_counts
        f1 = np.divide(2 * correct, denominator, out=np.zeros(n_classes), where=denominator != 0)
        samples.append((correct.sum() / weights.sum(), f1.mean()))
    low, high = np.quantile(samples, (0.025, 0.975), axis=0)
    return dict(accuracy_ci_low=low[0], accuracy_ci_high=high[0],
                macro_f1_ci_low=low[1], macro_f1_ci_high=high[1])


def plot_curves(folder, history, picks):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for (label, pick), color in zip(picks.items(), ("#286284", "#b85528")):
        run = history.loc[history["model"].eq(pick["name"]) & history["seed"].eq(SEED)]
        for ax, metric in zip(axes, ("loss", "accuracy")):
            ax.plot(run["epoch"], run[f"training_{metric}"], color=color, label=f"{label} Training")
            ax.plot(run["epoch"], run[f"validation_{metric}"], color=color, linestyle="--",
                    label=f"{label} Validation tune")
            ax.set(xlabel="Epoch", ylabel="Cross-entropy" if metric == "loss" else "Accuracy")
            ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.savefig(folder / "learning_curves.png", dpi=160)
    plt.close(fig)


def plot_confusion(folder, name, matrix, classes):
    size = len(classes)
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, sums, out=np.zeros_like(matrix, dtype=float), where=sums != 0)
    heatmap = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
    ax.set(title=f"{name} · 행 정규화 혼동행렬", xlabel="예측 클래스", ylabel="실제 클래스")
    if size <= 12:
        ax.set(xticks=range(size), yticks=range(size), xticklabels=classes, yticklabels=classes)
        ax.tick_params(axis="x", labelrotation=25)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=9,
                    color="white" if normalized[i, j] > 0.6 else "black")
    else:
        ax.set(xlabel="예측 클래스 인덱스 (전체 이름은 CSV)", ylabel="실제 클래스 인덱스")
    fig.colorbar(heatmap, ax=ax, label="실제 클래스 내 예측 비율")
    fig.savefig(folder / f"{name}_confusion.png", dpi=160)
    plt.close(fig)


def write_diagnostics(folder):
    history = pd.read_csv(folder / "learning_history.csv")
    best = pd.read_csv(folder / "hyperparameter_ranking.csv").iloc[0]["model"]
    candidates = list(dict.fromkeys(("default", best, "epochs_60")))
    rows = []
    for (setting, seed), run in history.loc[history["model"].isin(candidates)].groupby(["model", "seed"]):
        minimum = run.loc[run["validation_loss"].idxmin()]
        last = run.iloc[-1]
        rows.append(dict(setting=setting, seed=seed, min_validation_loss_epoch=int(minimum["epoch"]),
                         final_epoch=int(last["epoch"]),
                         training_loss_at_min_validation_loss=minimum["training_loss"],
                         final_training_loss=last["training_loss"], minimum_validation_loss=minimum["validation_loss"],
                         final_validation_loss=last["validation_loss"],
                         validation_error_at_min_loss=1 - minimum["validation_accuracy"],
                         final_validation_error=1 - last["validation_accuracy"]))
    save_csv(pd.DataFrame(rows), folder, "overfitting_check.csv")

    runs = history.loc[history["model"].eq(best)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for column, (seed, run) in enumerate(runs.groupby("seed")):
        min_epoch = run.loc[run["validation_loss"].idxmin(), "epoch"]
        # 초반 큰 변동을 제외하여 수렴 이후의 작은 변화가 보이게 한다.
        tail_start = max(1, min(min_epoch - 2, run["epoch"].max() - 8))
        tail = run.loc[run["epoch"].ge(tail_start)]
        for row, signal in enumerate(("training_loss", "validation_loss")):
            ax = axes[row, column]
            ax.plot(tail["epoch"], tail[signal], marker=".", color=("#286284", "#b85528")[row])
            ax.axvline(min_epoch, color="gray", linestyle="--", label="Minimum validation loss")
            ax.set(title=f"Seed {seed} · {signal.replace('_', ' ')}", xlabel="Epoch", ylabel="Cross-entropy")
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(folder / "overfitting_check.png", dpi=160)
    plt.close(fig)

    metrics = pd.read_csv(folder / "metrics.csv")
    names = ("training_majority", "training_class_frequency", "softmax_default", "softmax_tuned")
    ticks = ("Majority", "Class frequency", "Softmax default", "Softmax tuned")
    positions = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, metric in zip(axes.flat, ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
        for offset, role, color in ((-0.18, CHECK, "#286284"), (0.18, TEST, "#b85528")):
            values = metrics.loc[metrics["split"].eq(role)].set_index("model").loc[list(names), metric]
            ax.bar(positions + offset, values, width=0.36, label=role, color=color)
        ax.set(title=metric.replace("_", " "), xticks=positions, xticklabels=ticks)
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(folder / "classification_metrics.png", dpi=160)
    plt.close(fig)


def evaluate_task(folder, target, frames, scaler, classes, priors, picks, device):
    metrics, per_class, class_counts, times, prediction_rows = [], [], [], [], []
    models = {name: nn.Linear(len(JOINTS), len(classes)).to(device) for name in picks}
    for name, model in models.items():
        model.load_state_dict(picks[name]["state"])
    for role in (TRAIN, TUNE, CHECK, TEST):
        rows = frames.loc[frames["role"].eq(role)]
        counts = rows[target].value_counts(dropna=False)
        vocab = pd.Index(classes).union(pd.Index(counts.index.dropna()))
        labels = counts.reindex(vocab, fill_value=0).rename_axis("class_name").reset_index(name="frames")
        labels = pd.concat([labels, pd.DataFrame({"class_name": ["(missing)"],
                                                 "frames": [rows[target].isna().sum()]})], ignore_index=True)
        class_counts.append(labels.assign(split=role, share=labels["frames"] / len(rows)))
        if role == TRAIN:
            continue
        rows = rows.dropna(subset=[target])
        extras = sorted(set(rows[target]) - set(classes))
        evaluated_classes = [*classes, *extras]
        data = make_dataset(rows, target, scaler, evaluated_classes, device)
        truth = data.tensors[1].cpu().numpy()
        rng = np.random.default_rng(SEED + 100)
        predicted = {"training_majority": np.full(len(truth), priors.argmax()),
                     "training_class_frequency": rng.choice(len(priors), size=len(truth), p=priors)}
        probabilities = {}
        for name, model in models.items():
            probs, predicted[name], _ = predict(model, DeviceBatches(data, 4096), device)
            probabilities[name] = probs
            if role == CHECK:
                times.extend(dict(split=role, model=name, **row) for row in benchmark(model, data.tensors[0], device))
        pred_frame = rows[[*KEYS, "product"]].assign(split=role, true_label=rows[target])
        for name, prediction in predicted.items():
            result, detail = metrics_for(name, truth, prediction, evaluated_classes)
            known = truth < len(classes)
            result.update(split=role, frames=len(truth), unseen_frames=int((~known).sum()))
            if name in probabilities and known.any():
                probs = probabilities[name][known, truth[known]].clip(np.finfo(np.float32).tiny)
                result.update(loss_known_labels=float(-np.log(probs).mean()), fit_seconds=picks[name]["fit_seconds"])
            if role in (CHECK, TEST) and name == "softmax_tuned":
                result.update(bootstrap_metrics(truth, prediction, rows["video_id"], len(evaluated_classes)))
                matrix = confusion_matrix(truth, prediction, labels=np.arange(len(evaluated_classes)))
                label = "validation_check" if role == CHECK else "test"
                table = pd.DataFrame(matrix, index=pd.Index(evaluated_classes, name="true_class"),
                                     columns=evaluated_classes)
                save_csv(table, folder, f"{label}_confusion.csv", index=True)
                plot_confusion(folder, label, matrix, evaluated_classes)
            metrics.append(result)
            per_class.append(detail.rename(columns={"behavior": "class_name"}).assign(split=role))
            pred_frame[f"prediction_{name}"] = np.asarray(evaluated_classes)[prediction]
        prediction_rows.append(pred_frame)
    save_csv(pd.DataFrame(metrics), folder, "metrics.csv")
    save_csv(pd.concat(per_class, ignore_index=True), folder, "per_class_metrics.csv")
    save_csv(pd.concat(class_counts, ignore_index=True), folder, "class_distribution.csv")
    save_csv(pd.DataFrame(times), folder, "inference_timing.csv")
    save_csv(pd.concat(prediction_rows, ignore_index=True), folder, "predictions.csv")


def run(eda, out):
    start = time.perf_counter()
    device, status, gpu = cuda_device()
    manifest = read_manifest(eda)
    train_path, val_path = (eda / "training_results/frames.csv", eda / "results/frames.csv")
    development = pd.concat([read_frames(train_path, manifest, (TRAIN,)),
                             read_frames(val_path, manifest, (TUNE, CHECK))], ignore_index=True)
    out.mkdir(parents=True, exist_ok=False)
    split_counts = manifest.groupby("role", sort=False).agg(frames=("source_file", "size"), videos=("video_id", "nunique"))
    save_csv(split_counts.reset_index(), out, "split_counts.csv")
    if any(font.name == "Noto Sans CJK KR" for font in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["axes.unicode_minus"] = False

    fitted = {}
    for task, target in TASKS.items():
        print(f"\n{task} Softmax", flush=True)
        labeled = development.dropna(subset=[target])
        train = labeled.loc[labeled["role"].eq(TRAIN)]
        tuning = labeled.loc[labeled["role"].eq(TUNE)]
        classes = sorted(train[target].unique())
        if not set(tuning[target]).issubset(classes):
            raise ValueError(f"튜닝 분할에 학습되지 않은 라벨이 있습니다: {task}")
        observed = train[target].value_counts().reindex(classes).to_numpy()
        scaler = StandardScaler().fit(train[JOINTS].to_numpy(dtype=float))
        picks, grid, ranking, history = tune_models(make_dataset(train, target, scaler, classes, device),
                                                     make_dataset(tuning, target, scaler, classes, device), classes, device)
        folder = out / task
        folder.mkdir()
        save_csv(grid, folder, "hyperparameters_by_seed.csv")
        save_csv(ranking.reset_index(), folder, "hyperparameter_ranking.csv")
        save_csv(history, folder, "learning_history.csv")
        for name, pick in picks.items():
            torch.save(dict(model_state_dict=pick["state"], classes=classes, feature_names=JOINTS, target=target,
                            mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), params=pick["params"],
                            run_name=pick["name"], seed=SEED), folder / f"{name}.pt")
        preprocessor = dict(feature_names=JOINTS, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                            fit_frames=len(train), classes=classes, train_class_counts=observed.tolist())
        (folder / "preprocessor.json").write_text(json.dumps(preprocessor, ensure_ascii=False, indent=2), encoding="utf-8")
        plot_curves(folder, history, picks)
        fitted[task] = target, scaler, classes, observed / observed.sum(), picks

    # 두 과제의 설정과 가중치가 저장된 뒤 최종 평가 행을 준비한다.
    test = read_frames(val_path, manifest, (TEST,))
    frames = pd.concat([development, test], ignore_index=True)
    for task, (target, scaler, classes, priors, picks) in fitted.items():
        evaluate_task(out / task, target, frames, scaler, classes, priors, picks, device)
        write_diagnostics(out / task)
    metadata = dict(pytorch=str(torch.__version__), cuda_build=torch.version.cuda, cuda_used=True,
                    gpu=gpu.name, gpu_total_mib=gpu.total_memory / 2**20, nvidia_smi=status,
                    tuning_seeds=SEEDS, saved_seed=SEED, bootstrap_repetitions=BOOTSTRAPS,
                    selection="mean Validation tune macro F1; tune loss breaks ties",
                    macro_labels="fixed Training vocabulary, plus any unseen labels in the evaluated split; zero division is 0",
                    prior_test_exposure="Official Validation including current Test appeared in earlier EDA and evaluation.",
                    joint_unit="unverified; no physical validity inferred", elapsed_seconds=time.perf_counter() - start)
    (out / "run_summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    run(Path(__file__).resolve().parent, options.output)
