"""Inspect frozen Softmax predictions and the original joint annotations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

from pca_practice import JOINTS, save_csv
from softmax_experiment import CHECK, TRAIN, TUNE, read_frames, read_manifest
from matplotlib import font_manager, pyplot as plt


PAIRS = (("상품 파지", "파지 실패"), ("상품 이송", "상품 이송 실패"))
FAILURE_LABELS = tuple(failure for _, failure in PAIRS)


def development_frames(eda):
    manifest = read_manifest(eda)
    training = read_frames(eda / "training_results/frames.csv", manifest, (TRAIN,))
    validation = read_frames(eda / "results/frames.csv", manifest, (TUNE, CHECK))
    return manifest, training, validation


def audit_json(path, row, target):
    raw = json.loads(path.read_text(encoding="utf-8"))
    joints = raw.get("robot_joint_value", {})
    return dict(behavior_matches=raw.get("robot_behaviors") == row["behavior"],
                object_matches=raw.get("object_name") == row["product"],
                video_matches=raw.get("data_key", {}).get("video") == row["video_id"],
                joint_keys_match=set(joints) == set(JOINTS),
                joint_values_match=all(j in joints and np.isclose(joints[j], row[j], atol=1e-10, rtol=0) for j in JOINTS),
                target=target, json_fields="|".join(sorted(raw)))


def inspect_predictions(eda, out, train, val):
    for task, target in (("behavior", "behavior"), ("object", "product")):
        source = eda / "softmax_experiment_results" / task
        pred = pd.read_csv(source / "predictions.csv")
        pred = pred.loc[pred["split"].isin([TUNE, CHECK])].rename(columns={"prediction_softmax_tuned": "prediction"})
        source_metrics = pd.read_csv(source / "per_class_metrics.csv")
        detail = source_metrics.loc[source_metrics["model"].eq("softmax_tuned") & source_metrics["split"].isin([TUNE, CHECK])].copy()
        frequency = pred.groupby(["split", "prediction"]).size()
        detail["predicted_frames"] = frequency.reindex(pd.MultiIndex.from_frame(detail[["split", "class_name"]]), fill_value=0).to_numpy()
        detail["training_frames"] = detail["class_name"].map(train[target].value_counts()).fillna(0).astype(int)
        save_csv(detail, out, f"{task}_class_audit.csv")
        errors = pred.loc[pred["prediction"].ne(pred["true_label"])]
        confusions = (errors.groupby(["split", "true_label", "prediction"]).size().rename("frames").reset_index()
                      .sort_values(["split", "frames"], ascending=[True, False]))
        save_csv(confusions, out, f"{task}_error_pairs.csv")
        merged = errors.merge(val[["source_file", *JOINTS]], on="source_file", validate="1:1")
        groups = merged.groupby(["split", "true_label", "prediction"])
        popular = confusions.groupby("split", sort=False).head(5)
        if task == "behavior":
            popular = pd.concat([popular, confusions.loc[confusions["true_label"].isin(FAILURE_LABELS)]])
        checks = []
        for _, key in popular.drop_duplicates().iterrows():
            sample = groups.get_group((key["split"], key["true_label"], key["prediction"])).head(2)
            for _, row in sample.iterrows():
                original = eda.parent / "robot_validation" / row["source_file"]
                checks.append({**row[["source_file", "video_id", "split", "true_label", "prediction"]].to_dict(),
                               **audit_json(original, row, target)})
        save_csv(pd.DataFrame(checks), out, f"{task}_original_json_audit.csv")


def inspect_joint_overlap(out, train, val):
    scaler = StandardScaler().fit(train[JOINTS].to_numpy(dtype=float))
    train = train.copy()
    val = val.copy()
    for frame in (train, val):
        frame["posture_group"] = frame.groupby(JOINTS, sort=False).ngroup()
    summaries, examples, nearest, distributions = [], [], [], []
    for name, split in ((TRAIN, train), (TUNE, val.loc[val["role"].eq(TUNE)]),
                        (CHECK, val.loc[val["role"].eq(CHECK)])):
        for target in ("behavior", "product"):
            groups = split.dropna(subset=[target]).groupby("posture_group", sort=False)
            conflicts = groups[target].nunique().loc[lambda x: x.gt(1)].index
            involved = split.loc[split["posture_group"].isin(conflicts)]
            summaries.append(dict(split=name, target=target, distinct_postures=groups.ngroups,
                                  conflicting_postures=len(conflicts), rows_in_conflicts=len(involved)))
            example = (involved.loc[involved["posture_group"].isin(conflicts[:10])]
                       .drop_duplicates(["posture_group", target]))
            examples.append(example[["source_file", "video_id", "product", "behavior", "posture_group", *JOINTS]]
                            .assign(split=name, target=target))
    for normal, failed in PAIRS:
        trees = {}
        references = {}
        for label in (normal, failed):
            reference = train.loc[train["behavior"].eq(label)].reset_index(drop=True)
            references[label] = reference
            trees[label] = cKDTree(scaler.transform(reference[JOINTS].to_numpy(dtype=float)))
            for joint in JOINTS:
                q1, median, q3 = reference[joint].quantile([.25, .5, .75])
                distributions.append(dict(behavior=label, joint=joint, q1=q1, median=median, q3=q3))
        for label, other in ((normal, failed), (failed, normal)):
            rows = val.loc[val["behavior"].eq(label)].copy()
            values = scaler.transform(rows[JOINTS].to_numpy(dtype=float))
            same, _ = trees[label].query(values)
            opposite, indices = trees[other].query(values)
            nearest.append(rows[["source_file", "video_id", "role", "behavior"]].assign(
                nearest_same=same, nearest_opposite=opposite, opposite_is_closer=opposite < same,
                opposite_label=other, opposite_file=references[other].iloc[indices]["source_file"].to_numpy()))
    save_csv(pd.DataFrame(summaries), out, "exact_posture_conflicts.csv")
    save_csv(pd.concat(examples, ignore_index=True), out, "conflict_examples.csv")
    save_csv(pd.concat(nearest, ignore_index=True), out, "paired_nearest_neighbors.csv")
    save_csv(pd.DataFrame(distributions), out, "paired_joint_quartiles.csv")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    labels = [label for pair in PAIRS for label in pair]
    for ax, joint in zip(axes.flat, JOINTS):
        ax.boxplot([train.loc[train["behavior"].eq(label), joint] for label in labels],
                   tick_labels=labels, showfliers=False)
        ax.set(title=joint, ylabel="기록 관절값")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "normal_failure_joint_overlap.png", dpi=150)
    plt.close(fig)


def configure_plots():
    if any(font.name == "Noto Sans CJK KR" for font in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["axes.unicode_minus"] = False


def matched_neighbors(out, train, val):
    scaler = StandardScaler().fit(train[JOINTS].to_numpy(dtype=float))
    measures = []
    for normal, failed in PAIRS:
        references = {label: scaler.transform(train.loc[train["behavior"].eq(label), JOINTS].to_numpy(dtype=float))
                      for label in (normal, failed)}
        reference_count = min(map(len, references.values()))
        for seed in (42, 43):
            rng = np.random.default_rng(seed)
            trees = {label: cKDTree(values[rng.choice(len(values), reference_count, replace=False)])
                     for label, values in references.items()}
            for label, other in ((normal, failed), (failed, normal)):
                for role in (TUNE, CHECK):
                    sample = val.loc[val["behavior"].eq(label) & val["role"].eq(role), JOINTS]
                    features = scaler.transform(sample.to_numpy(dtype=float))
                    same = trees[label].query(features)[0]
                    opposite = trees[other].query(features)[0]
                    measures.append(dict(behavior=label, split=role, seed=seed, reference_per_label=reference_count,
                                         query_frames=len(sample), nearest_same_median=np.median(same),
                                         nearest_opposite_median=np.median(opposite),
                                         opposite_is_closer=(opposite < same).mean()))
    save_csv(pd.DataFrame(measures), out, "matched_reference_neighbors.csv")


def plot_pair_pca(eda, out, val):
    scale = pd.read_csv(eda / "pca_results/scaler.csv", index_col="joint").loc[JOINTS]
    basis = pd.read_csv(eda / "pca_results/components.csv", index_col="joint").loc[JOINTS, ["PC1", "PC2"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, (normal, failure) in zip(axes, PAIRS):
        for label, color in ((normal, "#286584"), (failure, "#b95735")):
            values = val.loc[val["behavior"].eq(label) & val["role"].eq(CHECK), JOINTS].to_numpy(dtype=float)
            x = (values - scale["mean"].to_numpy()) / scale["scale"].to_numpy()
            pc = (x - scale["pca_center"].to_numpy()) @ basis.to_numpy()
            ax.scatter(*pc.T, color=color, alpha=.5, s=13, label=f"{label} ({len(pc)})")
        ax.set(xlabel="PC1", ylabel="PC2", title="Validation check")
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(out / "paired_behavior_pca.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=False)
    configure_plots()
    _, train_frames, val_frames = development_frames(root)
    inspect_predictions(root, args.output, train_frames, val_frames)
    inspect_joint_overlap(args.output, train_frames, val_frames)
    matched_neighbors(args.output, train_frames, val_frames)
    plot_pair_pca(root, args.output, val_frames)
