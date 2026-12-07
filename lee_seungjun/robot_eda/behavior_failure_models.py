"""Fold-local features, neighbours, and classifiers for the behavior experiment."""

import time

import numpy as np
import torch
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from lightgbm import LGBMClassifier
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch.nn import functional as F
from xgboost import XGBClassifier

from autoencoder_practice import BASE as AE_BASE, fit_ae, make_ae
from pca_practice import JOINTS
from softmax_error_experiment import build_model, sample_plan

KS = (1, 3, 5, 7, 11, 15, 21, 31, 51)
DISTANCES = ("euclidean", "manhattan", "minkowski3", "mahalanobis")
VOTES = ("uniform", "inverse", "inverse_square", "gaussian")
TREES = ("DecisionTree", "RandomForest", "ExtraTrees", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost")
META = ("product", "speed", "trajectory")
FEATURES = ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7_oracle", "F7_conditions")
TREE_SEED = 42


class FeatureMap:
    def __init__(self, frame):
        self.scaler = StandardScaler().fit(frame[JOINTS].to_numpy(dtype=float))

    def fit(self, frame, name, device, seed=42):
        self.name = name
        z = self.scaler.transform(frame[JOINTS].to_numpy(dtype=float))
        if name == "F1":
            self.transformer = PolynomialFeatures(2, include_bias=False).fit(z)
        elif name == "F3":
            self.transformer = MiniBatchKMeans(n_clusters=10, batch_size=2048, n_init=3,
                                               max_iter=100, random_state=seed).fit(z)
        elif name == "F4":
            self.pca = PCA(n_components=4, svd_solver="full").fit(z)
            self.transformer = GaussianMixture(n_components=7, reg_covar=.001, max_iter=60,
                                               random_state=seed).fit(self.pca.transform(z))
        elif name in ("F5", "F5_latent"):
            self.transformer = PCA(n_components=4, svd_solver="full").fit(z)
        elif name in ("F6", "F6_joint"):
            values = torch.as_tensor(z, dtype=torch.float32, device=device)
            config = dict(AE_BASE, latent=3, epochs=12, batch_size=2048)
            weights, self.ae_fit, _ = fit_ae(values, values, config, seed=seed)
            self.transformer = make_ae(config)
            self.transformer.load_state_dict(weights)
            self.transformer.eval()
        elif name.startswith("F7"):
            self.columns = META if name.endswith("oracle") else META[1:]
            self.transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                frame[list(self.columns)].fillna("(missing)")
            )
        elif name == "time":
            self.delta_values = ([f"{prefix}_{name}" for prefix in ("previous", "delta", "recorded_rate") for name in JOINTS]
                                 +["delta_norm", "time_gap_recorded"])
        elif name not in ("F0", "F2"):
            raise ValueError(name)
        self.output_scaler = None
        if name != "F0":
            self.output_scaler = StandardScaler().fit(self.raw(frame, z))
        return self

    def raw(self, frame, z):
        name = self.name
        if name == "F0":
            return z
        if name == "F1":
            return self.transformer.transform(z)
        if name == "F2":
            delta = z[:, :-1]-z[:, 1:]
            groups = tuple(stat(value, axis=1) for value in (z[:, :3], z[:, 3:]) for stat in (np.mean, np.std))
            return np.column_stack((z, delta, np.abs(delta), *groups))
        if name == "F3":
            distances = self.transformer.transform(z)
            nearest = distances.argmin(axis=1)
            return np.column_stack((z, distances, distances.min(axis=1), np.eye(10)[nearest]))
        if name == "F4":
            projected = self.pca.transform(z)
            gm = self.transformer
            delta = projected[:, None, :]-gm.means_
            distance = np.sqrt(np.maximum(np.einsum("nci,cij,ncj->nc", delta, gm.precisions_, delta), 0.))
            return np.column_stack((z, gm.predict_proba(projected), gm.score_samples(projected), distance))
        if name in ("F5", "F5_latent"):
            projected = self.transformer.transform(z)
            return np.column_stack((z, projected)) if name == "F5" else projected
        if name in ("F6", "F6_joint"):
            with torch.inference_mode():
                q = torch.tensor(z, dtype=torch.float32)
                latent = self.transformer.encoder(q)
                joint_error = (self.transformer.decoder(latent)-q).square()
                error = joint_error.mean(dim=1)
            if name == "F6_joint":
                return np.column_stack((z, latent.numpy(), error.numpy(), joint_error.numpy()))
            return np.column_stack((z, latent.numpy(), error.numpy()))
        if name.startswith("F7"):
            return np.column_stack((z, self.transformer.transform(frame[list(self.columns)].fillna("(missing)"))))
        if name == "time":
            return np.column_stack((z, frame[self.delta_values].to_numpy(float)))
        raise ValueError(name)

    def transform(self, frame):
        z = self.scaler.transform(frame[JOINTS].to_numpy(dtype=float))
        features = self.raw(frame, z)
        if self.output_scaler is not None:
            features = self.output_scaler.transform(features)
        return features.astype(np.float32, copy=False)


class NeighborModel:
    def __init__(self, x, y, metric):
        self.metric, self.y = metric, y
        self.class_count = int(y.max())+1
        self.factor = None
        self.condition = None
        if metric == "mahalanobis":
            cov = np.cov(x.astype(float), rowvar=False)
            self.condition = float(np.linalg.cond(cov))
            ridge = max(float(np.trace(cov))/len(cov)*1e-4, 1e-8)
            self.factor = np.linalg.cholesky(cov+ridge*np.eye(len(cov)))
        self.p = {"manhattan": 1., "minkowski3": 3.}.get(metric, 2.)
        self.x = self.whiten(x)
        self.tree = cKDTree(self.x)
        self.frequency = np.bincount(y)
        self.radius = None

    def whiten(self, x):
        return x if self.factor is None else solve_triangular(self.factor, x.T, lower=True).T

    def query(self, x, k):
        distance, index = self.tree.query(self.whiten(x), k=max(k+1, 2), p=self.p, workers=2)
        return distance[:, :k], index[:, :k]

    def vote(self, neighbors, k, weight="uniform", balance="none"):
        steps, idx = (part[:, :k] for part in neighbors)
        exact = steps <= 1e-10
        if weight == "uniform":
            power = np.ones_like(steps)
        elif weight == "gaussian":
            width = np.maximum(steps[:, [-1]], 1e-10)
            power = np.exp(-.5*np.square(steps/width))
        else:
            power = np.maximum(steps, 1e-10)**(-2 if weight == "inverse_square" else -1)
        if weight != "uniform":
            power = np.where(exact.any(axis=1, keepdims=True), exact, power)
        classes = self.y[idx]
        if balance in ("inverse_frequency", "rare_sqrt"):
            base = self.frequency.max()/self.frequency
            power *= (base if balance == "inverse_frequency" else np.sqrt(base).clip(max=5.))[classes]
        elif balance == "local_density":
            if self.radius is None:
                self.radius = self.tree.query(self.x, k=9, p=self.p, workers=2)[0][:, -1]
            positive = self.radius[self.radius > 1e-8]
            reference = np.median(positive) if len(positive) else 1.
            power *= (reference/np.maximum(self.radius[idx], reference*.05))**.5
        offset = (np.arange(len(classes))*self.class_count)[:, None]
        count = np.bincount((classes+offset).ravel(), weights=power.ravel(),
                            minlength=len(classes)*self.class_count).reshape(-1, self.class_count)
        return (count/count.sum(axis=1, keepdims=True)).astype(np.float32)


def tree_model(name, seed=42, **kwargs):
    common = dict(random_state=seed, **kwargs)
    if name == "DecisionTree":
        return DecisionTreeClassifier(min_samples_leaf=5, **common)
    if name == "RandomForest":
        return RandomForestClassifier(n_jobs=2, **{"n_estimators": 100, "max_depth": 18, **common})
    if name == "ExtraTrees":
        return ExtraTreesClassifier(n_jobs=2, **{"n_estimators": 100, "max_depth": 20, **common})
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(early_stopping=False, **{"max_iter": 100, **common})
    if name == "XGBoost":
        return XGBClassifier(n_jobs=2, tree_method="hist", **{"max_depth": 6, "n_estimators": 100, **common})
    if name == "LightGBM":
        return LGBMClassifier(n_jobs=2, verbosity=-1, **{"n_estimators": 100, "num_leaves": 31, **common})
    if name == "CatBoost":
        return CatBoostClassifier(thread_count=2, verbose=False, allow_writing_files=False,
                                  **{"iterations": 100, "depth": 6, **common})
    if name == "BalancedRandomForest":
        return BalancedRandomForestClassifier(n_jobs=2, **{"n_estimators": 100, **common})
    if name == "Logistic":
        return LogisticRegression(max_iter=400, **common)
    raise ValueError(name)


def fit_tree(name, x, y, seed=42, sample_weight=None, **params):
    model = tree_model(name, seed, **params)
    if sample_weight is None:
        model.fit(x, y)
    else:
        model.fit(x, y, sample_weight=sample_weight)
    return model


def fit_network(x, labels, device, classes, *, seed=42, method="none", epochs=20, lr=.001):
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    model = build_model(x.shape[1], classes, nonlinear=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mode = method if method in ("weighted_ce", "random_oversampling", "random_undersampling",
                                 "weighted_random_sampler") else "none"
    fixed, probabilities, weights = sample_plan(y, mode, seed)
    batch_size = 2048
    if method == "focal":
        weights = torch.sqrt(torch.bincount(y).max()/torch.bincount(y)).clamp(max=5.)
    steps = 0
    for _ in range(epochs):
        if probabilities is None:
            indices = fixed[torch.randperm(len(fixed), device=device, generator=rng)]
        else:
            indices = torch.multinomial(probabilities, len(y), replacement=True, generator=rng)
        for idx in indices.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            if classes == 2:
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], y[idx].float(), reduction="none")
            else:
                loss = F.cross_entropy(logits, y[idx], reduction="none")
            if method == "focal":
                loss = (1.-(-loss).exp()).square()*loss
            if weights is not None:
                weight = weights[y[idx]]
                loss = (loss*weight).sum()/weight.sum()
            else:
                loss = loss.mean()
            loss.backward()
            optimizer.step()
            steps += 1
    torch.cuda.synchronize(device)
    return model.eval(), len(fixed), steps


@torch.inference_mode()
def network_scores(model, x, device, classes):
    values = torch.as_tensor(x, dtype=torch.float32, device=device)
    logits = torch.cat([model(batch) for batch in values.split(8192)])
    if classes == 2:
        p = logits[:, 0].sigmoid()
        return torch.stack((1-p, p), dim=1).cpu().numpy()
    return logits.softmax(dim=1).cpu().numpy()


def fit_and_score(name, x, y, query, device, *, seed=42, params=None, weight=None):
    start = time.perf_counter()
    extra = {}
    params = params or {}
    torch.cuda.reset_peak_memory_stats(device)
    if name == "MLP":
        model, samples, steps = fit_network(x, y, device, int(y.max())+1, seed=seed, **params)
        extra.update(samples_per_epoch=samples, optimizer_steps=steps)
    else:
        model = fit_tree(name, x, y, seed, weight, **params)
    trained = time.perf_counter()
    if name == "MLP":
        result = network_scores(model, query, device, int(y.max())+1)
    else:
        result = model.predict_proba(query)
    return result.astype(np.float32), model, dict(
        fit_seconds=trained-start, score_seconds=time.perf_counter()-trained,
        peak_cuda_mib=torch.cuda.max_memory_allocated(device)/2**20 if name == "MLP" else 0.,
        **extra,
    )
