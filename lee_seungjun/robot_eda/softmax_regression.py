"""저장된 데이터 분할로 FP32 CUDA Softmax Regression을 학습한다."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pca_practice import JOINTS, save_csv
from matplotlib import font_manager, pyplot as plt

SEED = 42
BATCH_SIZE = 1024
LEARNING_RATE = .001
EPOCHS = 30


def cuda_device():
    status = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
         "--format=csv,noheader"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    print(f"nvidia-smi (GPU, 드라이버, 전체 VRAM, 현재 사용량) {status}", flush=True)
    available = torch.cuda.is_available()
    print(f"PyTorch {torch.__version__}, CUDA 빌드 {torch.version.cuda}, CUDA 사용 가능 {available}")
    if not available:
        raise RuntimeError("CUDA를 사용할 수 없습니다. CUDA 지원 PyTorch 및 드라이버 상태를 확인하세요.")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"학습 장치 {props.name}, 전체 VRAM {props.total_memory / 2**20:.0f} MiB", flush=True)
    return device, status, props


def make_loader(csv_path, manifest_rows, scaler, classes, shuffle):
    frame_values = pd.read_csv(csv_path, usecols=["source_file", *JOINTS]).set_index("source_file")
    raw = frame_values.loc[manifest_rows["source_file"], JOINTS].to_numpy()
    features = (raw - scaler["mean"].to_numpy()) / scaler["scale"].to_numpy()
    targets = pd.Categorical(manifest_rows["behavior"], categories=classes).codes
    if (targets < 0).any() or not np.isfinite(features).all():
        raise ValueError(f"알 수 없는 행동 라벨 또는 비유한 관절값: {csv_path}")
    dataset = TensorDataset(torch.tensor(features, dtype=torch.float32),
                            torch.tensor(targets, dtype=torch.long))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, pin_memory=True,
                      generator=torch.Generator().manual_seed(SEED))


def train_model(model, loader, device, *, learning_rate=LEARNING_RATE, epochs=EPOCHS,
                weight_decay=0.0, optimizer_name="Adam", validation_loader=None, verbose=True):
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW,
                       "SGD": torch.optim.SGD}[optimizer_name]
    optimizer = optimizer_class(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(features)  # z = Wx + b
            loss = loss_fn(logits, targets)  # CrossEntropyLoss가 log-softmax를 내부에서 계산한다.
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(targets)
            correct += (logits.argmax(dim=1) == targets).sum()

        n = len(loader.dataset)
        loss_value, accuracy = total_loss.item() / n, correct.item() / n
        row = {"epoch": epoch, "training_loss": loss_value, "training_accuracy": accuracy}
        if validation_loader is not None:
            val_loss, val_accuracy = validation_epoch_metrics(model, validation_loader, device, loss_fn)
            row.update(validation_loss=val_loss, validation_accuracy=val_accuracy)
        history.append(row)
        if verbose:
            print(f"Epoch {epoch:02d}/{epochs}  loss={loss_value:.5f}  accuracy={accuracy:.2%}",
                  flush=True)
    return pd.DataFrame(history)


@torch.inference_mode()
def validation_epoch_metrics(model, loader, device, loss_fn):
    model.eval()
    loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(features)
        loss += loss_fn(logits, targets) * len(targets)
        correct += (logits.argmax(dim=1) == targets).sum()
    return loss.item() / len(loader.dataset), correct.item() / len(loader.dataset)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # 확률을 저장하는 최종 추론에서만 Softmax를 호출한다.
        probabilities.append(torch.softmax(model(features), dim=1).cpu())
        targets.append(labels.cpu())
    probs = torch.cat(probabilities)
    return probs.numpy(), probs.argmax(dim=1).numpy(), torch.cat(targets).numpy()


def metrics_for(name, truth, pred, classes):
    row = {"model": name, "accuracy": accuracy_score(truth, pred)}
    indices = list(range(len(classes)))
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, pred, labels=indices, average=average, zero_division=0,
        )
        row.update({f"{average}_precision": precision, f"{average}_recall": recall,
                    f"{average}_f1": f1})
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=indices, zero_division=0,
    )
    detail = pd.DataFrame({"model": name, "behavior": classes, "precision": precision,
                           "recall": recall, "f1": f1, "support": support})
    return row, detail


def plots(out, history, matrix, classes):
    if any(font.name == "Noto Sans CJK KR" for font in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    else:
        classes = [f"C{i}" for i in range(len(classes))]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    axes[0].plot(history["epoch"], history["training_loss"])
    axes[0].set(title="Training cross-entropy", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(history["epoch"], 100 * history["training_accuracy"])
    axes[1].set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    heatmap = ax.imshow(matrix, cmap="Blues")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, f"{count:,}", ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "black")
    ax.set(xticks=range(len(classes)), xticklabels=classes, yticks=range(len(classes)),
           yticklabels=classes, xlabel="Predicted behavior", ylabel="True behavior",
           title="Validation confusion matrix")
    ax.tick_params(axis="x", labelrotation=25)
    fig.colorbar(heatmap, ax=ax, shrink=.8)
    fig.savefig(out / "validation_confusion.png", dpi=150)
    plt.close(fig)


def run(train_csv, official_val_csv, manifest_path, scaler_path, out):
    device, status, gpu = cuda_device()
    torch.manual_seed(SEED)
    manifest = pd.read_csv(manifest_path)
    train = manifest.loc[manifest["split"].eq("Training")]
    validation = manifest.loc[manifest["split"].eq("Validation")]
    classes = sorted(train["behavior"].unique())
    if len(classes) != 6:
        raise ValueError(f"Training 행동 라벨이 6개여야 합니다: {classes}")
    if manifest.groupby("video_id")["split"].nunique().gt(1).any():
        raise ValueError("분할 간 공통 영상 ID가 있습니다.")
    majority = train["behavior"].value_counts().idxmax()
    scaler = pd.read_csv(scaler_path, index_col="joint").loc[JOINTS]
    train_loader = make_loader(train_csv, train, scaler, classes, shuffle=True)

    model = nn.Linear(6, 6, dtype=torch.float32).to(device)
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    history = train_model(model, train_loader, device)
    torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated(device) / 2**20
    peak_reserved = torch.cuda.max_memory_reserved(device) / 2**20
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    used_vram = (total_vram - free_vram) / 2**20
    print(f"학습 시간 {training_seconds:.2f}초, 전체 GPU 사용량 {used_vram:.0f} MiB, "
          f"PyTorch 학습 피크 할당 {peak_allocated:.2f} MiB / 예약 {peak_reserved:.2f} MiB", flush=True)

    # 마지막 epoch의 가중치를 평가 전에 확정한다. Test의 특징·라벨은 사용하지 않는다.
    torch.save({
        "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "feature_names": JOINTS, "classes": classes,
        "mean": scaler["mean"].tolist(), "scale": scaler["scale"].tolist(),
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED,
    }, out / "softmax_weights.pt")
    save_csv(history, out, "training_history.csv")

    validation_loader = make_loader(official_val_csv, validation, scaler, classes, shuffle=False)
    probs, pred, truth = predict(model, validation_loader, device)
    majority_pred = np.full_like(truth, fill_value=classes.index(majority))
    metrics, details = [], []
    for name, labels in (("softmax_regression", pred), ("training_majority", majority_pred)):
        row, detail = metrics_for(name, truth, labels, classes)
        metrics.append(row)
        details.append(detail)
    save_csv(pd.DataFrame(metrics), out, "validation_metrics.csv")
    save_csv(pd.concat(details, ignore_index=True), out, "validation_per_class.csv")
    matrix = confusion_matrix(truth, pred, labels=list(range(len(classes))))
    save_csv(pd.DataFrame(matrix, index=pd.Index(classes, name="true_behavior"), columns=classes),
             out, "validation_confusion.csv", index=True)

    predictions = validation[["source_file", "video_id", "behavior"]].copy()
    predictions["predicted_behavior"] = np.asarray(classes)[pred]
    for class_index, behavior in enumerate(classes):
        predictions[f"prob_{behavior}"] = probs[:, class_index]
    save_csv(predictions, out, "validation_predictions.csv")
    summary = {
        "training_frames": len(train), "validation_frames": len(validation),
        "test_evaluated": False, "majority_training_class": majority,
        "gpu": gpu.name, "pytorch": torch.__version__, "pytorch_cuda": torch.version.cuda,
        "dtype": "float32", "nvidia_smi": status, "training_seconds": training_seconds,
        "vram_total_mib": gpu.total_memory / 2**20, "gpu_used_after_training_mib": used_vram,
        "training_peak_allocated_mib": peak_allocated, "training_peak_reserved_mib": peak_reserved,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "seed": SEED,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    plots(out, history, matrix, classes)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("official_validation_csv", type=Path)
    parser.add_argument("split_manifest", type=Path)
    parser.add_argument("scaler_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.training_csv, args.official_validation_csv, args.split_manifest,
        args.scaler_csv, args.output)
