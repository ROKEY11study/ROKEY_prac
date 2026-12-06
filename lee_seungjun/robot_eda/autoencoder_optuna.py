"""Optimize the Autoencoder with a bounded, Validation-tune-only TPE study."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from optuna.visualization import matplotlib as optuna_plots
from threadpoolctl import threadpool_limits

from autoencoder_practice import BASE, DIMS, development, fit_ae, save_fit, standard_values
from pca_practice import save_csv
from softmax_error_diagnostics import configure_plots
from softmax_experiment import SEEDS
from softmax_regression import cuda_device
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm


def configuration(trial):
    depth = trial.suggest_int("hidden_layers", 1, 3)
    width = trial.suggest_categorical("hidden_width", [16, 32, 64, 128])
    return dict(latent=trial.suggest_int("latent", min(DIMS), max(DIMS)),
                hidden=tuple(max(8, width // 2**i) for i in range(depth)),
                learning_rate=trial.suggest_float("learning_rate", 1e-5, .01, log=True),
                batch_size=trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
                decay=trial.suggest_categorical("decay", [0., 1e-5, 1e-4, 1e-3]),
                dropout=trial.suggest_categorical("dropout", [0., .05, .10, .20]),
                activation=trial.suggest_categorical("activation", ["ReLU", "LeakyReLU", "GELU"]),
                optimizer=trial.suggest_categorical("optimizer", ["Adam", "AdamW"]),
                epochs=trial.suggest_categorical("epochs", [14, 22, 30]),
                patience=trial.suggest_categorical("patience", [4, 7, 10]))


def plot_parallel_coordinates(table, out):
    complete = table.loc[table["state"].eq("COMPLETE")].copy()
    candidates = ("latent", "hidden_layers", "hidden_width", "learning_rate", "batch_size", "activation", "optimizer")
    axes = [(name, complete[f"params_{name}"]) for name in candidates
            if complete[f"params_{name}"].nunique() > 1]
    loss = complete["value"].to_numpy()
    series = []
    limits = []
    for name, column in axes:
        if pd.api.types.is_numeric_dtype(column):
            values = column.to_numpy(dtype=float)
            features = np.log10(values) if name == "learning_rate" else values
            series.append((features - features.min()) / (features.max() - features.min()))
            limits.append((f"{values.min():.3g}", f"{values.max():.3g}"))
        else:
            codes, categories = pd.factorize(column, sort=True)
            series.append(codes / (len(categories) - 1))
            limits.append((str(categories[0]), str(categories[-1])))
    loss_log = np.log10(loss)
    series.append((loss_log - loss_log.min()) / max(np.ptp(loss_log), 1e-12))
    limits.append((f"{loss.min():.3g}", f"{loss.max():.3g}"))
    cmap = plt.get_cmap("viridis")
    norm = LogNorm(vmin=loss.min(), vmax=max(loss.max(), loss.min() * (1+1e-9)))
    fig, ax = plt.subplots(figsize=(12, 5.2), layout="constrained")
    positions = np.arange(len(series))
    for i, row in enumerate(np.column_stack(series)):
        ax.plot(positions, row, color=cmap(norm(loss[i])), alpha=.75)
    ax.vlines(positions, 0, 1, color="gray", linewidth=.7, alpha=.45)
    for x, (bottom, top) in zip(positions, limits):
        ax.text(x, -.07, bottom, ha="center", va="top", fontsize=8)
        ax.text(x, 1.06, top, ha="center", va="bottom", fontsize=8)
    ax.set(xticks=positions, xticklabels=[name for name, _ in axes] + ["MSE (log)"],
           ylim=(-.16, 1.18), yticks=[], title="Completed Optuna trials · variable axes")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="Validation tune MSE")
    fig.savefig(out / "parallel_coordinate.png", dpi=155)
    plt.close(fig)


def study_figures(study, out):
    configure_plots()
    history = optuna_plots.plot_optimization_history(study)
    history.figure.savefig(out / "optimization_history.png", dpi=155, bbox_inches="tight")
    plt.close(history.figure)
    importance = optuna_plots.plot_param_importances(study)
    importance.figure.savefig(out / "parameter_importance.png", dpi=155, bbox_inches="tight")
    plt.close(importance.figure)
    plot_parallel_coordinates(study.trials_dataframe(), out)


def run(eda, out, trials):
    if not (out / "base_run.json").is_file():
        raise FileNotFoundError("Complete the base Autoencoder comparison before starting Optuna.")
    if not 1 <= trials <= 30:
        raise ValueError("The initial Optuna budget is at most 30 trials.")
    stage = out / "optuna"
    stage.mkdir(exist_ok=False)
    start = time.perf_counter()
    device, _, _ = cuda_device()
    _, train_rows, tune_rows, _ = development(eda)
    scaler = joblib.load(out / "scaler.joblib")
    train, tune = (standard_values(rows, scaler, device) for rows in (train_rows, tune_rows))
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEEDS[0], n_startup_trials=7),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for dimension in DIMS:
        study.enqueue_trial(dict(latent=dimension, hidden_layers=2, hidden_width=32,
                                 learning_rate=BASE["learning_rate"], batch_size=1024, decay=0., dropout=0.,
                                 activation="ReLU", optimizer="Adam", epochs=30, patience=7))
    epochs = []

    def objective(trial):
        config = configuration(trial)
        trial.set_user_attr("config", config)

        def checkpoint(epoch, value):
            epochs.append(dict(trial=trial.number, epoch=epoch, validation_tune_mse=value))
            trial.report(value, epoch)
            if trial.should_prune():
                print(f"Optuna {trial.number + 1}/{trials} pruned at epoch {epoch}: MSE={value:.6f}", flush=True)
                raise optuna.TrialPruned()

        _, score, _ = fit_ae(train, tune, config, SEEDS[0], checkpoint)
        for key in ("selected_epoch", "epochs_ran", "seconds", "peak_cuda_mib"):
            trial.set_user_attr(key, score[key])
        print(f"Optuna {trial.number + 1}/{trials}: d={config['latent']} MSE={score['tune_mse']:.6f}", flush=True)
        return score["tune_mse"]

    study.optimize(objective, n_trials=trials, n_jobs=1)
    save_csv(study.trials_dataframe(), stage, "trials.csv")
    save_csv(pd.DataFrame(epochs), stage, "trial_epoch_mse.csv")
    best = study.best_trial
    winners, histories = [], []
    for seed in SEEDS:
        row, history = save_fit(out, "optuna_selected", train, tune, best.user_attrs["config"], seed)
        winners.append(row)
        histories.append(history)
    save_csv(pd.DataFrame(winners), stage, "retrained_models.csv")
    save_csv(pd.concat(histories, ignore_index=True), stage, "retrained_history.csv")
    result = dict(best_trial=best.number, validation_tune_mse=best.value, params=best.params,
                  config=best.user_attrs["config"], budget=trials, retraining_seeds=SEEDS,
                  completed=sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
                  pruned=sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
                  optuna=optuna.__version__, seconds=time.perf_counter()-start)
    (stage / "best_parameters.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    study_figures(study, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=30)
    options = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, options.output, options.trials)
