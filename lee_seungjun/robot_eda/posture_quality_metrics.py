"""Metrics and plots for matched static posture generation comparisons."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

from posture_generation import JOINTS, MIN_TUNE_VIDEOS, PAIR, SEEDS, correlation, w1
from softmax_experiment import CHECK, TEST
from softmax_error_diagnostics import configure_plots


TRIANGLE = np.triu_indices(len(JOINTS), 1)
NOVELTY_TOL = 1e-8
METRICS = [
    "w1", "correlation_mae", "mmd2", "outside_rate", "boundary_rate",
    "diversity", "diversity_vs_observed", "nearest_train_mean", "nearest_train_p95",
    "train_copy_rate", "duplicate_rate", "generation_ms", "rejection_rate",
]


def outside(values, lower, upper):
    return (values < lower) | (values > upper)


def train_bandwidth(values):
    distances = pdist(values)
    positive = distances[distances > 0]
    return float(np.median(positive)) if positive.size else 1.0


def mmd2(x, y, bandwidth):
    """Biased Gaussian kernel estimate, including the within-sample diagonal."""
    width = 2 * bandwidth**2
    within_x = (len(x) + 2 * np.exp(-pdist(x, "sqeuclidean") / width).sum()) / len(x)**2
    within_y = (len(y) + 2 * np.exp(-pdist(y, "sqeuclidean") / width).sum()) / len(y)**2
    between = np.exp(-cdist(x, y, "sqeuclidean") / width).mean()
    return float(max(0, within_x + within_y - 2 * between))


def geometry(values, training, lower, upper):
    nearest = cdist(values, training, metric="euclidean").min(axis=1)
    at_boundary = np.isclose(values, lower, atol=NOVELTY_TOL, rtol=0) | np.isclose(
        values, upper, atol=NOVELTY_TOL, rtol=0)
    return dict(outside_rate=outside(values, lower, upper).any(axis=1).mean(),
                boundary_rate=at_boundary.any(axis=1).mean(), diversity=pdist(values).mean(),
                nearest_train_mean=nearest.mean(), nearest_train_p95=np.quantile(nearest, .95),
                train_copy_rate=(nearest <= NOVELTY_TOL).mean(),
                duplicate_rate=1 - len(np.unique(np.round(values, 8), axis=0)) / len(values))


def compare(observed, generated, bandwidth, spatial):
    errors = np.abs(correlation(observed)[TRIANGLE] - correlation(generated)[TRIANGLE])
    valid = np.isfinite(errors)
    real_diversity = pdist(observed).mean() if len(observed) > 1 else np.nan
    return dict(**spatial, w1=w1(observed, generated).mean(), mmd2=mmd2(observed, generated, bandwidth),
                valid_correlations=int(valid.sum()), correlation_mae=errors[valid].mean() if valid.any() else np.nan,
                real_diversity=real_diversity,
                diversity_vs_observed=spatial["diversity"] / real_diversity if real_diversity > 0 else np.nan)


def summaries(rows, baseline):
    eligible = rows.loc[rows["videos"].ge(MIN_TUNE_VIDEOS)]
    measures = [*METRICS, "real_diversity"]
    condition = eligible.groupby(["split", *PAIR, "method"], sort=False)[measures].mean().reset_index()
    group = condition.groupby(["split", "method"], sort=False)
    summary = group[measures].mean().join(group.size().rename("conditions")).reset_index()
    # A near-constant condition must not dominate the pooled diversity ratio.
    summary["diversity_vs_observed"] = summary["diversity"] / summary["real_diversity"]
    rng = np.random.default_rng(SEEDS[0] + 900)
    bootstrap = []
    for split, group in condition.groupby("split"):
        for score in ("w1", "mmd2", "outside_rate", "diversity"):
            paired = group.pivot(index=PAIR, columns="method", values=score)
            indexes = rng.integers(0, len(paired), size=(2000, len(paired)))
            for method in paired.columns.drop(baseline):
                delta = (paired[method] - paired[baseline]).to_numpy()
                low, high = np.quantile(delta[indexes].mean(axis=1), [.025, .975])
                bootstrap.append(dict(split=split, method=method, metric=score, baseline=baseline,
                                      conditions=len(delta), difference=delta.mean(), ci_low=low, ci_high=high))
    return summary, condition, pd.DataFrame(bootstrap)


def condition_diagnostics(prior, measured, support, selected):
    old = pd.read_csv(prior / "condition_metrics.csv")
    latent = old.loc[old["split"].eq(TEST)].pivot(index=PAIR, columns="method", values="mean_wasserstein")
    latent = latent[["pca3", "ae3", "pca3_roundtrip", "ae3_roundtrip"]].rename(columns=lambda col: f"{col}_w1")
    new = measured.loc[measured["split"].eq(TEST)].pivot(index=PAIR, columns="method", values="w1")
    new = new.rename(columns=lambda col: f"{col}_w1")
    details = support.merge(new.join(latent).reset_index(), on=PAIR, how="left")
    fields = ["split", *PAIR, "method"]
    details = details.merge(
        measured.loc[measured["split"].eq(TEST) & measured["method"].eq("original_gmm"), [*fields, "outside_rate"]]
        .drop(columns=["split", "method"]).rename(columns={"outside_rate": "original_gmm_outside_rate"}), on=PAIR, how="left")
    choices = selected.loc[selected["method"].eq("refit_gmm"), [*PAIR, "k", "covariance", "reg_covar"]]
    details = details.merge(choices, on=PAIR, how="left")
    details["original_minus_empirical_w1"] = details["original_gmm_w1"] - details["empirical_w1"]
    association = []
    columns = ["training_videos", "tune_videos", "train_unique_rate", "original_gmm_outside_rate",
               "pca3_roundtrip_w1", "ae3_roundtrip_w1"]
    for feature in columns:
        for score in ("original_gmm_w1", "original_minus_empirical_w1", "pca3_w1", "ae3_w1"):
            data = details[[feature, score]].dropna()
            if data[feature].nunique() > 1 and data[score].nunique() > 1:
                rho = spearmanr(data[feature], data[score]).statistic
                association.append(dict(feature=feature, outcome=score, rho=rho, conditions=len(data)))
    return details, pd.DataFrame(association)


def plot_comparison(out, summary, conditions):
    configure_plots()
    shown = summary.loc[summary["split"].isin((CHECK, TEST))]
    names = list(dict.fromkeys(shown["method"]))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    for ax, score, title in zip(axes.flat, ("w1", "mmd2", "outside_rate", "generation_ms"),
                                ("Mean joint Wasserstein", "Gaussian kernel MMD²",
                                 "Any joint outside Training range", "Generate 512 rows · ms")):
        shown.pivot(index="method", columns="split", values=score).reindex(names).plot.bar(ax=ax, rot=25)
        ax.set(title=title, xlabel="")
        ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "method_comparison.png", dpi=145)
    plt.close(fig)

    test = shown.loc[shown["split"].eq(TEST)]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for row in test.itertuples():
        ax.scatter(row.diversity_vs_observed, row.w1, label=row.method)
    ax.axvline(1, color="gray", linewidth=1)
    ax.legend(fontsize=8, ncol=2)
    ax.set(xlabel="Generated / Test mean pairwise distance", ylabel="Mean joint Wasserstein",
           title="Test · diversity and distribution fidelity")
    ax.grid(alpha=.2)
    fig.savefig(out / "diversity_tradeoff.png", dpi=145)
    plt.close(fig)

    matrix = conditions.loc[conditions["split"].eq(TEST)].pivot(index=PAIR, columns="method", values="w1")
    delta = matrix.drop(columns="original_gmm").sub(matrix["original_gmm"], axis=0)
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    limit = np.abs(delta.to_numpy()).max()
    image = ax.imshow(delta, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    ax.set(xticks=range(len(delta.columns)), yticks=range(len(delta)),
           yticklabels=[" / ".join(key) for key in delta.index],
           title="Test W1 difference versus original GMM")
    ax.set_xticklabels(delta.columns, rotation=25, ha="right")
    fig.colorbar(image, ax=ax, label="Difference · negative favors comparison method")
    fig.savefig(out / "condition_w1_deltas.png", dpi=145)
    plt.close(fig)
