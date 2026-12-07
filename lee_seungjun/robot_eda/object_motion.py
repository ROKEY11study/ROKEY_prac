"""Build object-conditioned numerical motions from the frozen AI Hub posture models."""

import argparse
from collections import Counter
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from joint_interpolation import METHODS, fit_curve
from posture_generation import JOINTS, OBJECTS, PAIR, SAMPLES, SEEDS, group_frames, raw_values
from posture_generation_quality import sample
from pca_practice import save_csv
from softmax_error_diagnostics import configure_plots
from softmax_experiment import TRAIN, read_frames, read_manifest


STAGES = ("이송 위치로 이동", "상품 파지", "상품 이송", "상품 하역")
MODES = ("knn", "observed")
WEIGHTS = (0.40, 0.25, 0.20, 0.15)


class PostureModels:
    def __init__(self, eda):
        self.source = eda / "posture_generation_results"
        self.quality = eda / "posture_generation_quality_results"
        self.files = [self.source / "conditional_models.joblib", self.quality / "quality_models.joblib",
                      self.source / "cluster_poses.csv", eda / "model_splits/split_manifest.csv",
                      eda / "object_clustering_results/validation_role_manifest.csv"]
        self.cluster = joblib.load(self.files[0])
        self.local = joblib.load(self.files[1])
        self.scaler = self.local["scaler"]
        for field in ("mean_", "scale_"):
            np.testing.assert_array_equal(getattr(self.scaler, field), getattr(self.cluster["scaler"], field))
        self.representatives = pd.read_csv(self.files[2])
        self.manifest = read_manifest(eda)
        self.train = group_frames(read_frames(eda / "training_results/frames.csv", self.manifest, (TRAIN,)))

    def candidates(self, key, mode, count, seed, rng):
        group = self.train.get(key)
        if group is None or mode == "knn" and key not in self.local["models"]:
            return None
        train = self.scaler.transform(raw_values(group))
        if mode == "knn":
            fit = self.local["models"][key]
            batches = [sample("knn_local", fit["reference"], fit["original"][seed], rng,
                              fit["choices"]["knn_local"])[0] for _ in range((count+SAMPLES-1)//SAMPLES)]
            return np.concatenate(batches)[:count], train, group, None, "saved_knn_local"

        table = self.representatives
        rows = table.loc[table["product"].eq(key[0]) & table["behavior"].eq(key[1])
                         & table["view"].eq("raw6") & table["seed"].eq(seed)]
        if not rows.empty:
            return self.scaler.transform(raw_values(rows)), train, group, rows.reset_index(drop=True), "saved_cluster_representative"
        # An observed representative remains available when too few rows supported fitting.
        index = np.argmin(cdist(train, train).mean(axis=1))
        representative = group.iloc[[index]].reset_index(drop=True)
        return train[[index]], train, group, representative, "observed_medoid_without_model"

    def chain(self, product, mode, count, seed, *, behaviors=STAGES, current_raw=None):
        rng = np.random.default_rng(seed)
        # A new sampling seed changes the draw while reusing a frozen fit.
        fit_seed = seed if seed in SEEDS else SEEDS[0]
        rows, pools = [], []
        current = None if current_raw is None else self.scaler.transform([current_raw])[0]
        for stage, behavior in enumerate(behaviors, 1):
            key = product, behavior
            payload = self.candidates(key, mode, count, fit_seed, rng)
            if payload is None:
                rows.append(dict(stage=stage, behavior=behavior, status="condition_without_saved_model",
                                 training_rows=len(self.train[key]) if key in self.train else 0))
                continue
            points, train, observations, representative, source = payload
            origin = np.median(train, axis=0) if current is None else current
            distances = cdist(points, train)
            nearest = distances.argmin(axis=1)
            movement = np.linalg.norm(points-origin, axis=1)
            fit = self.cluster["models"].get(key)
            if fit is None:
                centers = nll = np.full(len(points), np.nan)
                groups = components = np.full(len(points), -1)
            else:
                model = fit["raw6", fit_seed]
                kmeans = model["kmeans"]
                groups, components = kmeans.predict(points), model["gmm"].predict(points)
                centers = np.linalg.norm(points-kmeans.cluster_centers_[groups], axis=1)
                nll = -model["gmm"].score_samples(points)
            terms = np.column_stack((movement, distances.min(axis=1), centers, nll))
            available = np.isfinite(terms).all(axis=0)
            scores = rankdata(terms[:, available], axis=0) @ np.asarray(WEIGHTS)[available] / len(points)
            best = int(np.argmin(scores))
            raw = self.scaler.inverse_transform(points)
            for i, position in enumerate(raw):
                original = observations.iloc[nearest[i]]
                provenance = representative.iloc[i] if representative is not None else None
                row = dict(stage=stage, behavior=behavior, status="selected" if i == best else "candidate",
                           source=source, training_rows=len(train), candidate=i+1, score=scores[i],
                           raw_position=position.tolist(), kmeans_cluster=int(groups[i]) if fit else None,
                           gmm_component=int(components[i]) if fit else None,
                           standardized_move=movement[i], standardized_nearest=distances[i, nearest[i]],
                           center_distance=float(centers[i]) if fit else None,
                           negative_log_density=float(nll[i]) if fit else None,
                           nearest_training_file=original["source_file"], nearest_training_position=raw_values(observations.iloc[[nearest[i]]])[0].tolist())
                if provenance is not None:
                    row["observed_source_file"] = provenance["source_file"]
                    if source == "saved_cluster_representative":
                        row["representative_algorithm"] = provenance["algorithm"]
                pools.append(row)
                if i == best:
                    rows.append(row)
            current = points[best]
        return rows, pools


def order_evidence(model, eda):
    path = eda / "training_results/frames.csv"
    cols = ["source_file", "timestamp", "product", "behavior", "video_id"]
    frames = pd.read_csv(path, usecols=cols)
    train = model.manifest.loc[model.manifest["role"].eq(TRAIN), "source_file"]
    frames = frames.loc[frames["source_file"].isin(train) & frames["product"].isin(OBJECTS)]
    result = Counter()
    lengths = Counter()
    for (product, _), group in frames.dropna(subset=["timestamp"]).groupby(["product", "video_id"]):
        lengths[product, len(group)] += 1
        ordered = group.sort_values("timestamp")
        for left, right in zip(ordered.itertuples(), list(ordered.itertuples())[1:]):
            if left.timestamp < right.timestamp:
                result[product, left.behavior, right.behavior] += 1
    return (pd.DataFrame([dict(product=k[0], earlier=k[1], later=k[2], videos=v) for k, v in result.items()]),
            pd.DataFrame([dict(product=k[0], timestamped_rows=k[1], videos=v) for k, v in lengths.items()]))


def evaluate(positions, knots, method, dt):
    durations = []
    for _ in range(7):
        start = time.perf_counter_ns()
        curve = fit_curve(method, knots, positions)
        times, values = curve.sample(dt)
        durations.append(time.perf_counter_ns()-start)
    pos, vel, acc, jerk = values
    left = [curve.evaluate(knots[1:-1], d, side="left") for d in range(4)]
    right = [curve.evaluate(knots[1:-1], d) for d in range(4)]
    jumps = [np.abs(a-b).max(axis=0, initial=0.) for a,b in zip(left,right)]
    peaks = [np.abs(np.vstack((x, left[i]))).max(axis=0) for i,x in enumerate(values)]
    per_joint = pd.DataFrame(dict(joint=JOINTS, start_error=np.abs(pos[0]-positions[0]),
        goal_error=np.abs(pos[-1]-positions[-1]), travel=np.abs(np.diff(pos, axis=0)).sum(axis=0),
        peak_speed=peaks[1], peak_acceleration=peaks[2], peak_jerk=peaks[3],
        position_jump=jumps[0], velocity_jump=jumps[1], acceleration_jump=jumps[2], jerk_jump=jumps[3]))
    sequential = np.column_stack([times, *values])
    frame = pd.DataFrame(sequential, columns=["t", *(f"{label}_{j}" for label in ("q", "v", "a", "jerk") for j in JOINTS)])
    stats = per_joint.drop(columns="joint").max().to_dict()
    stats.update(total_travel=per_joint["travel"].sum(), generation_ms=np.median(durations)/1e6,
                 start_speed=np.abs(vel[0]).max(), goal_speed=np.abs(vel[-1]).max(),
                 start_acceleration=np.abs(acc[0]).max(), goal_acceleration=np.abs(acc[-1]).max(),
                 knot_error=np.abs(curve.evaluate(knots)-positions).max(),
                 max_step=np.diff(times).max(), sampled_rows=len(frame))
    return stats, per_joint, frame


def plot_curves(out, object_name, slug, mode, frames, stage_times):
    fig, axes = plt.subplots(4, 6, figsize=(17, 10), layout="constrained", sharex=True)
    for i, signal in enumerate(("q", "v", "a", "jerk")):
        for j, joint in enumerate(JOINTS):
            ax = axes[i, j]
            for name, frame in frames.items():
                ax.plot(frame["t"], frame[f"{signal}_{joint}"], linewidth=1.1, label=name)
            for boundary in stage_times[1:-1]:
                ax.axvline(boundary, linewidth=.6, color="gray", alpha=.4)
            if j == 0:
                ax.set_ylabel(signal)
            if i == 0:
                ax.set_title(joint)
            if i == 3:
                ax.set_xlabel("Time (s)")
    axes[0, -1].legend(fontsize=7, loc="best")
    fig.suptitle(f"{object_name} · {mode} · numerical interpolation in dataset coordinates")
    fig.savefig(out / f"{slug}_{mode}.png", dpi=125)
    plt.close(fig)


def run(eda, out, product_names, modes, count, seeds, stage_seconds, period):
    if count < 1 or not np.isfinite(stage_seconds) or stage_seconds <= 0:
        raise ValueError("Candidate count and stage duration must be positive.")
    models = PostureModels(eda)
    configure_plots()
    begin = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    metrics, joints, curves, selected, candidates = [], [], [], [], []
    evidence, support = order_evidence(models, eda)
    save_csv(evidence, out, "training_stage_order_evidence.csv")
    save_csv(support, out, "training_video_support.csv")
    for product_name in product_names:
        for mode in modes:
            for seed in seeds:
                stages, pool = models.chain(product_name, mode, count, seed)
                scope = dict(product=product_name, mode=mode, seed=seed)
                selected.extend(dict(**scope, **stage) for stage in stages)
                candidates.extend(dict(**scope, **row) for row in pool)
                path = [r for r in stages if r["status"] == "selected"]
                # The configured stage order is a demonstration sequence, never an episode claim.
                positions = np.asarray([r["raw_position"] for r in path])
                knots = stage_seconds*(np.asarray([r["stage"] for r in path])-path[0]["stage"])
                method_frames = {}
                for method in METHODS:
                    info, per_joint, frame = evaluate(positions, knots, method, period)
                    tags = dict(**scope, method=method, stage_count=len(path))
                    metrics.append(dict(**tags, **info))
                    joints.append(per_joint.assign(**tags))
                    curves.append(frame.assign(**tags))
                    method_frames[method] = frame
                if seed == seeds[0]:
                    plot_curves(out, product_name, OBJECTS[product_name], mode, method_frames, knots)
    save_csv(pd.DataFrame(selected), out, "selected_stages.csv")
    save_csv(pd.DataFrame(candidates), out, "candidate_scores.csv")
    save_csv(pd.DataFrame(metrics), out, "trajectory_metrics.csv")
    save_csv(pd.concat(joints), out, "joint_metrics.csv")
    pd.concat(curves).to_csv(out / "trajectory_samples.csv.gz", index=False, compression="gzip")
    provenance = {str(p.relative_to(eda)): hashlib.sha256(p.read_bytes()).hexdigest() for p in models.files}
    result = dict(dataset="AI Hub 71713", coordinate_system="unverified dataset joint units",
                  order="illustrative requested stages; evidence saved separately", ordered_stages=STAGES,
                  simulator_execution="blocked_source_robot_mapping", source_models=provenance,
                  seeds=seeds, seconds_per_stage=stage_seconds, sample_period=period,
                  seconds=time.perf_counter()-begin, trajectories=len(metrics))
    (out / "run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--object", choices=OBJECTS, action="append", dest="objects")
    parser.add_argument("--mode", choices=MODES, action="append", dest="modes")
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append", dest="seeds")
    parser.add_argument("--stage-seconds", type=float, default=2.)
    parser.add_argument("--period", type=float, default=.02)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent, args.output, args.objects or tuple(OBJECTS), args.modes or MODES,
            args.candidates, args.seeds or SEEDS, args.stage_seconds, args.period)
