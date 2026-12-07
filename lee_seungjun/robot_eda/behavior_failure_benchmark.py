"""Real CPU and CUDA inference timing on the locked outer-fold pipelines."""

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

from behavior_failure_analysis import load_data
from behavior_failure_models import FeatureMap, NeighborModel, TREES, fit_network, fit_tree, network_scores
from behavior_failure_nested import training_partitions
from behavior_failure_optimize import InnerPredictions, KNN_BASE
from pca_practice import save_csv
from sklearn.linear_model import LogisticRegression
from softmax_regression import cuda_device

BATCHES = (1, 32, 128)
REPEATS = 50
WARMUP = 10


class CudaNeighbors:
    """Exact distance with CUDA resident references and per-call input copy."""
    def __init__(self, model, device):
        self.model, self.device = model, device
        self.references = torch.as_tensor(model.x, dtype=torch.float32, device=device)

    def predict(self, values, k, vote, balance):
        q = torch.as_tensor(self.model.whiten(values), dtype=torch.float32, device=self.device)
        if self.model.p == 2.:
            distance = torch.cdist(q, self.references, p=2., compute_mode="donot_use_mm_for_euclid_dist")
        else:
            distance = torch.cdist(q, self.references, p=self.model.p)
        best = distance.topk(k, largest=False, sorted=True)
        return self.model.vote((best.values.cpu().numpy(), best.indices.cpu().numpy()), k, vote, balance)


class Pipeline:
    def __init__(self, name, mapper, estimator, options=None):
        self.name, self.mapper, self.estimator = name, mapper, estimator
        self.options = options or {}

    def prepare_inference(self, backend, device):
        if isinstance(self.estimator, dict):
            children = [Pipeline(**item).prepare_inference(backend, device) for item in self.estimator["children"]]
            fusion = self.estimator["fusion"]

            def ensemble(rows):
                scores = [child(rows) for child in children]
                if fusion == "Stacking":
                    return self.estimator["combiner"].predict_proba(np.column_stack(scores))
                if fusion == "Ensemble_weighted":
                    return sum(w*p for w, p in zip(self.estimator["weights"], scores))
                soft = np.mean(scores, axis=0)
                if fusion == "Ensemble_soft":
                    return soft
                hard = np.mean([np.eye(6)[p.argmax(1)] for p in scores], axis=0)
                return .999*hard+.001*soft
            return ensemble
        if isinstance(self.estimator, NeighborModel):
            args = tuple(self.options[k] for k in ("k", "vote", "balance"))
            if backend == "GPU":
                cuda = CudaNeighbors(self.estimator, device)
                return lambda rows: cuda.predict(self.mapper.transform(rows), *args)

            def cpu_knn(rows):
                query = self.mapper.transform(rows)
                return self.estimator.vote(self.estimator.query(query, args[0]), *args)
            return cpu_knn
        if isinstance(self.estimator, torch.nn.Module):
            target = device if backend == "GPU" else torch.device("cpu")
            self.estimator.to(target)
            return lambda rows: network_scores(self.estimator, self.mapper.transform(rows), target, classes=6)
        if backend == "CPU":
            return lambda rows: self.estimator.predict_proba(self.mapper.transform(rows))
        raise ValueError(f"{self.name} uses a CPU estimator.")


def locked_config(item):
    if "parameters" in item:
        return item["family"], item["feature"], item["parameters"]
    name = item["model"]
    if name in TREES or name == "BalancedRandomForest":
        return name, "F0", {}
    if name.startswith("MLP_"):
        return "MLP", "F0", {"method": name.removeprefix("MLP_")}
    if name.startswith(("KNN_F", "LightGBM_F")):
        family, feature = name.split("_", 1)
        return family, feature, KNN_BASE if family == "KNN" else {}
    if name == "XGBoost_cost_sensitive":
        return "XGBoost", "F0", {"cost_sensitive": True}
    candidate = re.fullmatch(r"KNN_(euclidean|manhattan|minkowski3|mahalanobis)_(uniform|inverse|inverse_square|gaussian)_k(\d+)(?:_(.+))?", name)
    if candidate:
        metric, vote, k, balance = candidate.groups()
        return "KNN", "F0", dict(metric=metric, vote=vote, k=int(k), balance=balance or "none")
    raise ValueError(f"No serialized benchmark recipe for {name}")


def choose_pipelines(frame, classes, device, folder, fold):
    fit = frame["fold"].ne(fold)
    data = frame.loc[fit]
    labels = pd.Index(classes).get_indexer(data["behavior"])
    setting = json.loads((folder / f"outer{fold}_chosen.json").read_text())
    policies = json.loads((folder / f"guarded_o{fold}_chosen.json").read_text())
    definitions = [
        ("KNN_uniform", "KNN", "F0", KNN_BASE),
        ("KNN_class_weighted", "KNN", "F0", {**KNN_BASE, "balance": "rare_sqrt"}),
        (
            "KNN_Pareto_F1", "KNN", "F0", setting["Optuna_KNN_F1"]["parameters"]
        ),
        ("MLP_raw", "MLP", "F0", {"epochs": 30}),
        ("RandomForest_raw", "RandomForest", "F0", {}),
        ("RandomForest_raw_serial", "RandomForest", "F0", {"n_jobs": 1}),
    ]
    for goal in ("F1", "AP"):
        item = setting[f"Optuna_Boosting_{goal}"]
        definitions.append((f"Boosting_Pareto_{goal}", item["family"], item["feature"], item["parameters"]))
        item = setting[f"Nested_final_{goal}"]
        if item["candidate"] not in ("Stacking", "Ensemble_soft", "Ensemble_hard"):
            definitions.append((f"Nested_final_{goal}", *locked_config(item)))
    for policy, item in policies.items():
        definitions.append((policy, *locked_config(item)))
    pipeline_dir = folder / "models"
    pipeline_dir.mkdir(exist_ok=True)

    def build(name, family, feature, params):
        mapper = FeatureMap(data).fit(data, feature, device)
        values = mapper.transform(data)
        if family == "KNN":
            model = NeighborModel(values, labels, params["metric"])
            if params["balance"] == "local_density":
                model.vote(model.query(values[:1], params["k"]), params["k"], params["vote"], params["balance"])
        elif family == "MLP":
            model = fit_network(values, labels, device, len(classes), **params)[0].cpu()
        else:
            params = params.copy()
            workers = params.pop("n_jobs", None)
            weight = None
            if params.pop("cost_sensitive", False):
                counts = np.bincount(labels)
                weight = np.sqrt(counts.max()/counts).clip(max=5.)[labels]
            model = fit_tree(family, values, labels, sample_weight=weight, **params)
            if workers is not None:
                model.set_params(n_jobs=workers)
        return dict(name=name, mapper=mapper, estimator=model, options=params)

    for name, family, feature, params in definitions:
        file = pipeline_dir / f"f{fold}_{name}.joblib"
        if not file.exists():
            joblib.dump(build(name, family, feature, params), file, compress=2)
        yield file, family, feature
    if setting["ensemble_diagnostics"]["eligible"]:
        def ensemble_file(fusion):
            return pipeline_dir / f"f{fold}_{fusion}.joblib"

        variants = ("Ensemble_soft", "Ensemble_weighted", "Stacking")
        if not all(ensemble_file(n).exists() for n in variants):
            outer_train, outer_held, inner = training_partitions(frame, fold, folder)
            truth = pd.Index(classes).get_indexer(frame["behavior"])
            context = InnerPredictions(frame, truth, outer_train, outer_held, inner, classes, device)
            knn = setting["Optuna_KNN_F1"]
            boost = setting["Optuna_Boosting_F1"]
            children = [joblib.load(pipeline_dir/f"f{fold}_{name}.joblib")
                        for name in ("KNN_Pareto_F1", "Boosting_Pareto_F1")]
            children.append(build("MLP_base", "MLP", "F0", {}))
            neural = context.oof("MLP", {}, "F0")
            meta_features = np.column_stack((context.oof("KNN", knn["parameters"]), context.oof(
                boost["family"], boost["parameters"], boost["feature"]), neural))
            combiner = LogisticRegression(C=.5, max_iter=400).fit(meta_features, truth[outer_train])
            alternatives = pd.read_csv(folder / f"weighted_voting_o{fold}_weights.csv")
            weights = alternatives.loc[alternatives["selected"], ["knn", "boosting", "mlp"]].iloc[0].to_list()
            for fusion in variants:
                joblib.dump(dict(name=fusion, mapper=None, estimator=dict(
                    children=children, fusion=fusion, combiner=combiner, weights=weights,
                )), ensemble_file(fusion), compress=2)
        for fusion in variants:
            yield ensemble_file(fusion), "Ensemble", "mixed"


def benchmark(pipeline, file, rows, backend, device, family, feature, load_seconds):
    predict = pipeline.prepare_inference(backend, device)
    rng = np.random.default_rng(42)
    torch.set_num_threads(2)
    result = []
    previous = psutil.Process().memory_info().rss
    for batch in BATCHES:
        query = [rows.iloc[rng.choice(len(rows), batch, replace=False)] for _ in range(REPEATS)]
        for sample in query[:WARMUP]:
            predict(sample)
        if backend == "GPU":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        clock = []
        peak = previous
        for sample in query:
            if backend == "GPU":
                torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            predict(sample)
            if backend == "GPU":
                torch.cuda.synchronize(device)
            clock.append((time.perf_counter_ns()-start)/1e6)
            peak = max(peak, psutil.Process().memory_info().rss)
        q = np.quantile(clock, (.5, .95, .99))
        result.append(dict(model=pipeline.name, family=family, feature=feature, backend=backend, batch=batch,
                           repetitions=REPEATS, warmup=WARMUP, mean_ms=np.mean(clock), p50_ms=q[0],
                           p95_ms=q[1], p99_ms=q[2], throughput_rows_s=1000*batch/np.mean(clock),
                           peak_rss_mib=peak/2**20, max_cuda_mib=torch.cuda.max_memory_allocated(device)/2**20
                           if backend=="GPU" else 0., model_bytes=file.stat().st_size,
                           initial_load_ms=load_seconds*1000))
    return result


def run(folder, fold):
    frame, classes = load_data()
    device, _, _ = cuda_device()
    held = frame.loc[frame["fold"].eq(fold)]
    held_id = np.sort(np.random.default_rng(172).choice(len(held), 512, replace=False))
    held_sample = held.iloc[held_id]
    rows, compatibility, reloaded = [], [], []
    expected = {
        "Nested_final_F1": ("optimize", "Nested_final_F1"),
        "Nested_final_AP": ("optimize", "Nested_final_AP"),
        "Guarded_F1": ("guarded", "Guarded_F1"),
        "Guarded_transfer": ("guarded", "Guarded_transfer"),
        "RandomForest_raw": ("screen", "RandomForest"),
        "RandomForest_raw_serial": ("screen", "RandomForest"),
        "Ensemble_soft": ("optimize", "Ensemble_soft"),
        "Ensemble_weighted": ("supplement", "Ensemble_weighted"),
        "Stacking": ("optimize", "Stacking"),
    }
    for file, family, feature in choose_pipelines(frame, classes, device, folder, fold):
        start = time.perf_counter()
        pipeline = Pipeline(**joblib.load(file))
        elapsed = time.perf_counter()-start
        if pipeline.name in expected:
            stage, candidate = expected[pipeline.name]
            with np.load(folder/f"{stage}_o{fold}_evaluation.npz") as saved:
                reference = saved[candidate][held_id]
            loaded = pipeline.prepare_inference("CPU", device)(held_sample)
            agreement = (reference.argmax(1)==loaded.argmax(1)).mean()
            error = np.max(np.abs(reference-loaded))
            reloaded.append(dict(model=pipeline.name, score_source=stage, fold=fold, rows=len(held_sample),
                                 argmax_agreement=agreement, max_score_difference=error))
        rows.extend(benchmark(pipeline, file, held, "CPU", device, family, feature, elapsed))
        if family in ("KNN", "MLP"):
            cpu = pipeline.prepare_inference("CPU", device)(held.iloc[:128])
            gpu = pipeline.prepare_inference("GPU", device)(held.iloc[:128])
            compatibility.append(dict(model=pipeline.name, sample_rows=len(cpu),
                                      argmax_agreement=(cpu.argmax(1)==gpu.argmax(1)).mean(),
                                      max_score_difference=np.max(np.abs(cpu-gpu))))
            rows.extend(benchmark(pipeline, file, held, "GPU", device, family, feature, elapsed))
        save_csv(pd.DataFrame(rows), folder, "inference_benchmark.csv")
        save_csv(pd.DataFrame(compatibility), folder, "cpu_gpu_prediction_check.csv")
        save_csv(pd.DataFrame(reloaded), folder, "saved_model_replay_check.csv")
    threshold = pd.read_csv(folder/"guarded_thresholds.csv")
    chosen = threshold.loc[threshold["fold"].eq(fold) & threshold["target_fpr"].eq(.01)]
    metadata = dict(fold=fold, classes=classes, inputs=[f"j{i}" for i in range(1, 7)],
                    alarm_rule="score > threshold", calibration="inner out-of-fold scores only",
                    alarms=chosen[["model", "scope", "target_fpr", "threshold"]].to_dict("records"))
    (folder/f"model_metadata_f{fold}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output, args.fold)
