"""Compare joint-space, PCA and Autoencoder clustering on the same object rows."""

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from object_clustering import OBJECTS, assign, internal_metrics
from pca_practice import JOINTS, save_csv
from softmax_experiment import SEEDS, TRAIN, TUNE
from matplotlib import pyplot as plt


VIEWS = ("raw", "pca3", "ae3")


def labels_for(model, values, training=False):
    if isinstance(model, DBSCAN):
        return model.labels_ if training else assign(model, values)
    return model.predict(values)


def fit_object_clusters(out, train_frame, tune_frame, train, tune):
    models, stability, representatives = {}, [], []
    for label in OBJECTS:
        train_mask = train_frame["product"].eq(label).to_numpy()
        tune_mask = tune_frame["product"].eq(label).to_numpy()
        product_train = train_frame.loc[train_mask].reset_index(drop=True)
        for view in VIEWS:
            scaler = StandardScaler().fit(train[view][train_mask])
            z = scaler.transform(train[view][train_mask])
            tune_z = scaler.transform(tune[view][tune_mask])
            distances = NearestNeighbors(n_neighbors=5).fit(z).kneighbors(z)[0][:, -1]
            eps = max(float(np.quantile(distances, .90)), np.finfo(float).eps)
            kmeans = dict(n_clusters=4, n_init=10)
            gmm = dict(n_components=4, covariance_type="full", reg_covar=1e-4, n_init=2, max_iter=300)
            groups = product_train["video_id"].unique()
            sample = np.random.default_rng(SEEDS[1]).choice(groups, size=round(.8 * len(groups)), replace=False)
            retained = product_train["video_id"].isin(sample).to_numpy()
            fits = {
                "K-means": (KMeans(**kmeans, random_state=SEEDS[0]).fit(z),
                            KMeans(**kmeans, random_state=SEEDS[1]).fit(z)),
                "GMM": (GaussianMixture(**gmm, random_state=SEEDS[0]).fit(z),
                        GaussianMixture(**gmm, random_state=SEEDS[1]).fit(z)),
                "DBSCAN": (DBSCAN(eps=eps, min_samples=5).fit(z), DBSCAN(eps=eps, min_samples=5).fit(z[retained])),
            }
            for name, (model, repeated) in fits.items():
                labels = labels_for(model, z, training=True)
                models[label, view, name] = scaler, model
                first, second = labels_for(model, tune_z), labels_for(repeated, tune_z)
                common = (first >= 0) & (second >= 0)
                stability.append(dict(product=label, view=view, model=name,
                                      repetition="80% Training videos" if name == "DBSCAN" else "alternate Training seed",
                                      tune_ari_all=adjusted_rand_score(first, second),
                                      tune_common_coverage=common.mean(),
                                      tune_ari_assigned=adjusted_rand_score(first[common], second[common]) if common.sum() > 1 else np.nan,
                                      tune_clusters_a=len(np.unique(first[first >= 0])), tune_clusters_b=len(np.unique(second[second >= 0]))))
                for cluster in np.unique(labels[labels >= 0]):
                    members = np.flatnonzero(labels == cluster)
                    if name == "K-means":
                        mean = model.cluster_centers_[cluster]
                    elif name == "GMM":
                        mean = model.means_[cluster]
                    else:
                        mean = z[members].mean(axis=0)
                    row = product_train.iloc[members[np.argmin(np.linalg.norm(z[members] - mean, axis=1))]]
                    center = scaler.inverse_transform(mean[None])[0]
                    representatives.append(dict(product=label, view=view, model=name, cluster=cluster,
                                                training_rows=len(members), representative_file=row["source_file"],
                                                representative_behavior=row["behavior"],
                                                **{f"center_{i+1}": value for i, value in enumerate(center)},
                                                **{joint: row[joint] for joint in JOINTS}))
    joblib.dump(models, out / "cluster_models.joblib", compress=3)
    save_csv(pd.DataFrame(stability), out, "cluster_stability.csv")
    save_csv(pd.DataFrame(representatives), out, "cluster_poses.csv")
    return models


def evaluate_clusters(out, models, splits):
    rows, counts = [], []
    for (product, view, algorithm), (scale, model) in models.items():
        for role, (frame, data) in splits.items():
            mask = frame["product"].eq(product).to_numpy()
            values = scale.transform(data[view][mask])
            labels = labels_for(model, values, training=role == TRAIN)
            evaluated = labels >= 0
            metrics = internal_metrics(values, labels)
            common = internal_metrics(data["raw"][mask], labels)
            clusters = metrics["assigned_clusters"]
            ch = calinski_harabasz_score(values[evaluated], labels[evaluated]) if 1 < clusters < evaluated.sum() else np.nan
            raw_ch = calinski_harabasz_score(data["raw"][mask][evaluated], labels[evaluated]) if np.isfinite(ch) else np.nan
            rows.append(dict(product=product, view=view, model=algorithm, split=role, frames=mask.sum(),
                             calinski_harabasz=ch, raw_silhouette=common["silhouette"],
                             raw_davies_bouldin=common["davies_bouldin"], raw_calinski_harabasz=raw_ch, **metrics))
            for cluster, count in zip(*np.unique(labels, return_counts=True)):
                counts.append(dict(product=product, view=view, model=algorithm, split=role, cluster=cluster, frames=count))
    scores = pd.DataFrame(rows)
    save_csv(scores, out, "cluster_metrics.csv")
    save_csv(pd.DataFrame(counts), out, "cluster_counts.csv")
    view = scores.loc[scores["split"].eq("Validation check")].groupby(["model", "view"])["raw_silhouette"].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    view.plot.bar(ax=ax, rot=0)
    ax.set(title="Silhouette measured in common 6D space · Validation check", ylabel="Mean over objects")
    ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "common_space_silhouette.png", dpi=150)
    plt.close(fig)


def plot_latent_spaces(out, frame, data, models, failures):
    mask = frame["product"].isin(OBJECTS).to_numpy()
    sample = frame.loc[mask].reset_index(drop=True)
    marker = ~sample["behavior"].isin(failures).to_numpy()
    rgba = plt.get_cmap("tab10").colors
    categories = {"Objects": sample["product"], "Behaviors": sample["behavior"],
                  "Failure labels": pd.Series(np.where(marker, "No failure label", "Failure label"))}
    for dim in (2, 3):
        points = data[f"ae{dim}"][mask]
        fig = plt.figure(figsize=(16, 5.5), layout="constrained")
        for i, (name, groups) in enumerate(categories.items(), 1):
            ax = fig.add_subplot(1, 3, i, projection="3d" if dim == 3 else None)
            for index, label in enumerate(groups.unique()):
                values = points[groups.eq(label).to_numpy()]
                ax.scatter(*values.T, label=label, color=rgba[index], s=9, alpha=.42, linewidths=0)
            ax.set(title=name, xlabel="z1", ylabel="z2")
            if dim == 3:
                ax.set_zlabel("z3")
            ax.legend(fontsize=7)
        fig.savefig(out / f"latent_{dim}d.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for ax, product in zip(axes.flat, OBJECTS):
        points = data["ae3"][frame["product"].eq(product).to_numpy()]
        scaler, kmeans = models[product, "ae3", "K-means"]
        noise = models[product, "ae3", "DBSCAN"][1].labels_ == -1
        for label in range(kmeans.n_clusters):
            member = points[kmeans.labels_ == label]
            if not len(member):
                continue
            ax.scatter(*member[:, :2].T, color=rgba[label], s=9, alpha=.4, linewidths=0)
            center = scaler.inverse_transform(kmeans.cluster_centers_[[label]])[0]
            distance = np.linalg.norm(scaler.transform(member) - kmeans.cluster_centers_[label], axis=1)
            ax.scatter(*member[distance.argmin(), :2], c="black", marker="*", s=65)
            ax.scatter(*center[:2], c="black", marker="x", s=34)
        ax.scatter(*points[noise, :2].T, facecolors="none", edgecolors="#a63825", s=20, linewidths=.6)
        ax.set(title=product, xlabel="z1", ylabel="z2")
    axes.flat[-1].set_visible(False)
    fig.suptitle("Training 3D code · x center · star observed representative · red circle DBSCAN noise")
    fig.savefig(out / "latent_cluster_centers.png", dpi=150)
    plt.close(fig)
