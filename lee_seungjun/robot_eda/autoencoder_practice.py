"""Train six-joint autoencoders and save the PCA reconstruction controls."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from threadpoolctl import threadpool_limits

from pca_practice import JOINTS, save_csv
from softmax_error_diagnostics import FAILURE_LABELS, configure_plots, development_frames
from softmax_experiment import CHECK, SEEDS, TEST, TRAIN, TUNE, model_state, read_frames
from softmax_regression import cuda_device
from matplotlib import pyplot as plt


DIMS = (1, 2, 3, 4, 5)
FRACTIONS = (.10, .25, .50, .75, 1.)
BASE = dict(hidden=(32, 16), learning_rate=.003, batch_size=1024, decay=0., dropout=0.,
            activation="ReLU", optimizer="Adam", epochs=28, patience=0)


class Autoencoder(nn.Module):
    """Map standardized joint values through a linear bottleneck and reconstruct them."""

    def __init__(self, latent, hidden, activation, dropout):
        super().__init__()
        activations = {"ReLU": nn.ReLU, "LeakyReLU": nn.LeakyReLU, "GELU": nn.GELU}
        activate = activations[activation]

        def block(widths):
            layers = []
            for current, next_width in zip(widths, widths[1:]):
                layers += [nn.Linear(current, next_width), activate()]
                if dropout:
                    layers.append(nn.Dropout(dropout))
            return layers

        self.encoder = nn.Sequential(*block((len(JOINTS), *hidden)), nn.Linear(hidden[-1], latent))
        self.decoder = nn.Sequential(*block((latent, *reversed(hidden))), nn.Linear(hidden[0], len(JOINTS)))

    def forward(self, joints):
        return self.decoder(self.encoder(joints))


def raw_values(frame):
    return frame[JOINTS].to_numpy(dtype=np.float64)


def standard_values(frame, scaler, device):
    return torch.as_tensor(scaler.transform(raw_values(frame)), device=device, dtype=torch.float32)


def make_ae(config):
    return Autoencoder(config["latent"], config["hidden"], config["activation"], config["dropout"])


@torch.inference_mode()
def score_mse(model, values):
    model.eval()
    total = torch.zeros((), device=values.device)
    for batch in values.split(8192):
        total += (model(batch) - batch).square().sum()
    return total.item() / values.numel()


def fit_ae(train, tune, config, seed, callback=None):
    device = train.device
    torch.manual_seed(seed)
    model = make_ae(config).to(device)
    optimizer_type = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config["optimizer"]]
    optimizer = optimizer_type(model.parameters(), lr=config["learning_rate"], weight_decay=config["decay"])
    generator = torch.Generator(device=device).manual_seed(seed)
    mse = nn.MSELoss()
    best_loss, best_epoch, state, history = float("inf"), 0, None, []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator, device=device)
        for indices in order.split(config["batch_size"]):
            inputs = train[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = mse(model(inputs), inputs)
            loss.backward()
            optimizer.step()
        val_loss = score_mse(model, tune)
        train_loss = score_mse(model, train)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        history.append((epoch, train_loss, val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch, state = val_loss, epoch, model_state(model)
        if callback is not None:
            callback(epoch, val_loss)
        if config["patience"] and epoch - best_epoch >= config["patience"]:
            break
    torch.cuda.synchronize(device)
    summary = dict(seed=seed, latent=config["latent"], selected_epoch=best_epoch, epochs_ran=epoch,
                   tune_mse=best_loss, training_mse=history[best_epoch - 1][1], seconds=time.perf_counter() - started,
                   peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                   parameters=sum(parameter.numel() for parameter in model.parameters()))
    history = pd.DataFrame(history, columns=["epoch", "training_mse", "validation_tune_mse"])
    return state, summary, history


def save_fit(out, run, train, tune, config, seed):
    state, summary, history = fit_ae(train, tune, config, seed)
    path = out / "models" / f"{run}_s{seed}.pt"
    torch.save(dict(weights=state, config=config, seed=seed, feature_order=JOINTS,
                    scaler="scaler.joblib", summary=summary), path)
    print(f"{run} seed={seed}: tune MSE={summary['tune_mse']:.6f} epoch={summary['selected_epoch']}, "
          f"{summary['seconds']:.1f}s", flush=True)
    return dict(run=run, file=str(path.relative_to(out)), bytes=path.stat().st_size, **summary), history.assign(run=run, seed=seed)


def plot_epoch_curves(out, history):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, dim in zip(axes.flat, DIMS):
        values = history.loc[history["run"].eq(f"base_d{dim}")].groupby("epoch").mean(numeric_only=True)
        ax.plot(values.index, values["training_mse"], label="Training")
        ax.plot(values.index, values["validation_tune_mse"], label="Validation tune")
        ax.set(title=f"Bottleneck {dim}", xlabel="Epoch", ylabel="MSE", yscale="log")
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    axes.flat[-1].set_visible(False)
    fig.savefig(out / "epoch_losses.png", dpi=150)
    plt.close(fig)


def size_experiment(out, train_frame, tune_frame, device):
    rows = []
    videos = train_frame["video_id"].unique()
    config = {**BASE, "latent": 3, "epochs": 16}
    for seed in SEEDS:
        shuffled = np.random.default_rng(seed).permutation(videos)
        for fraction in FRACTIONS:
            count = round(len(shuffled) * fraction)
            sample = train_frame.loc[train_frame["video_id"].isin(shuffled[:count])]
            scaler = StandardScaler().fit(raw_values(sample))
            train, tune = (standard_values(df, scaler, device) for df in (sample, tune_frame))
            _, stats, _ = fit_ae(train, tune, config, seed)
            rows.append(dict(fraction=fraction, training_rows=len(sample), videos=count, **stats))
    table = pd.DataFrame(rows)
    save_csv(table, out, "training_size_curve.csv")
    means = table.groupby("fraction").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, column in (("Training", "training_mse"), ("Validation tune", "tune_mse")):
        ax.plot(means["training_rows"], means[column], "o-", label=label)
    ax.set(xlabel="Training rows (nested video groups)", ylabel="MSE", title="3D Autoencoder · fixed 16 epoch budget")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(out / "training_size_curve.png", dpi=150)
    plt.close(fig)


def development(eda):
    manifest, train, validation = development_frames(eda)
    return manifest, train, validation.loc[validation["role"].eq(TUNE)], validation.loc[validation["role"].eq(CHECK)]


def fit_base(eda, out):
    start = time.perf_counter()
    device, status, gpu = cuda_device()
    manifest, train_frame, tune_frame, _ = development(eda)
    scaler = StandardScaler().fit(raw_values(train_frame))
    train, tune = (standard_values(frame, scaler, device) for frame in (train_frame, tune_frame))
    (out / "models").mkdir(parents=True, exist_ok=False)
    joblib.dump(scaler, out / "scaler.joblib")
    configure_plots()
    counts = manifest.groupby("role").agg(rows=("source_file", "size"), videos=("video_id", "nunique"))
    save_csv(counts.reset_index(), out, "split_counts.csv")
    pca_data = scaler.transform(raw_values(train_frame))
    pca_rows = []
    for dim in DIMS:
        start_pca = time.perf_counter()
        pca = PCA(n_components=dim, svd_solver="full").fit(pca_data)
        elapsed = time.perf_counter() - start_pca
        path = out / "models" / f"pca_d{dim}.joblib"
        joblib.dump(pca, path)
        tune_z = tune.cpu().numpy()
        mse = np.mean((pca.inverse_transform(pca.transform(tune_z)) - tune_z) ** 2)
        pca_rows.append(dict(latent=dim, file=str(path.relative_to(out)), seconds=elapsed,
                             bytes=path.stat().st_size, tune_mse=mse))
    save_csv(pd.DataFrame(pca_rows), out, "pca_training.csv")

    measurements, histories = [], []

    def run(name, source, config):
        for seed in SEEDS:
            m, h = save_fit(out, name, source, tune, config, seed)
            measurements.append(m)
            histories.append(h)

    for dim in DIMS:
        run(f"base_d{dim}", train, {**BASE, "latent": dim})
    mask = ~train_frame["behavior"].isin(FAILURE_LABELS).to_numpy()
    run("non_failure_d3", train[torch.as_tensor(mask, device=device)], {**BASE, "latent": 3})
    table = pd.concat(histories, ignore_index=True)
    chosen = table.loc[table["run"].eq("base_d3")].groupby("epoch").mean(numeric_only=True)
    minimum = chosen["validation_tune_mse"].idxmin()
    recent = chosen.tail(5).mean()
    at_best = chosen.loc[minimum]
    overfit = (recent["training_mse"] < at_best["training_mse"] and
               recent["validation_tune_mse"] > 1.01 * at_best["validation_tune_mse"])
    underfit = (at_best["validation_tune_mse"] > 1.05 * pca_rows[2]["tune_mse"] and
                abs(chosen["training_mse"].iloc[-6] - chosen["training_mse"].iloc[-1]) < .01 * recent["training_mse"])
    if overfit:
        for name, params in (("early_stop", {"patience": 5}), ("weight_decay", {"decay": .001}),
                             ("dropout", {"dropout": .1}), ("smaller", {"hidden": (16, 8)})):
            run(name, train, {**BASE, "latent": 3, **params})
    if underfit:
        for name, params in (("wider", {"hidden": (64, 32)}), ("deeper", {"hidden": (32, 24, 16)}),
                             ("different_lr", {"learning_rate": .001})):
            run(name, train, {**BASE, "latent": 3, **params})
    save_csv(pd.DataFrame(measurements), out, "base_training.csv")
    history = pd.concat(histories, ignore_index=True)
    save_csv(history, out, "base_history.csv")
    plot_epoch_curves(out, history)
    size_experiment(out, train_frame, tune_frame, device)
    run_info = dict(gpu=gpu.name, nvidia_smi=status, pytorch=str(torch.__version__), cuda=torch.version.cuda,
                    seeds=SEEDS, training_rows=len(train), non_failure_training_rows=int(mask.sum()),
                    base_seconds=time.perf_counter()-start, overfit_followups=bool(overfit),
                    underfit_followups=bool(underfit), d3_mean_minimum_epoch=int(minimum),
                    d3_min_validation_mse=float(at_best["validation_tune_mse"]),
                    d3_last5_validation_mse=float(recent["validation_tune_mse"]),
                    d3_last5_training_mse=float(recent["training_mse"]),
                    d3_training_mse_at_mean_minimum=float(at_best["training_mse"]))
    (out / "base_run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")


def load_ae(path, device):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = make_ae(stored["config"]).to(device)
    model.load_state_dict(stored["weights"])
    return model.eval(), stored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        fit_base(Path(__file__).resolve().parent, args.output)
