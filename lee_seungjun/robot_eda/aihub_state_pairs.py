"""Two observed endpoints. Fit posture transforms on Training only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, log_loss
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import joblib

import _runtime_compat  # Add sibling packages for historical script invocations.
from runtime.contracts import JOINTS

FAILURE = ["파지 실패", "상품 이송 실패"]


def transitions(pairs, left, right, name, out):
    counts = pairs.groupby(["role", "gap_bin", left, right], observed=True).size().rename("count").reset_index()
    counts["probability"] = counts["count"] / counts.groupby(
        ["role", "gap_bin", left], observed=True)["count"].transform("sum")
    counts.to_csv(out / f"{name}_transitions.csv", index=False)
    failure = pairs.groupby(["role", "gap_bin", left], observed=True)["next_failure"].agg(
        observations="size", failures="sum", probability="mean")
    failure.to_csv(out / f"{name}_failure_risk.csv")


def markov_reference(pairs, out):
    train=pairs[pairs["role"].eq("train")]
    records=[]
    for name in ("behavior","kmeans","gmm"):
        current, later=f"{name}_t",f"{name}_next"
        labels=sorted(set(train[current])|set(train[later]))
        prior=pd.Series(train[later].value_counts()).reindex(labels,fill_value=0).to_numpy()+1
        prior=prior/prior.sum()
        prior_failure=(train["next_failure"].sum()+1)/(len(train)+2)
        for gap_conditioned in (False,True):
            keys=[current,"gap_bin"] if gap_conditioned else [current]
            table=train.groupby(keys+[later]).size().unstack(fill_value=0).reindex(
                columns=labels,fill_value=0)+1
            table=table.div(table.sum(axis=1),axis=0)
            risk=train.groupby(keys)["next_failure"].agg(["size","sum"])
            risk=(risk["sum"]+1)/(risk["size"]+2)
            for role in ("val","test"):
                held=pairs[pairs["role"].eq(role)]
                indexes=pd.MultiIndex.from_frame(held[keys]) if gap_conditioned else held[current]
                probabilities=table.reindex(indexes).fillna(dict(zip(labels,prior))).to_numpy()
                failure=risk.reindex(indexes).fillna(prior_failure).to_numpy()
                records.append(dict(state=name,gap_conditioned=gap_conditioned,role=role,
                    observations=len(held),accuracy=np.mean(np.asarray(labels)[probabilities.argmax(1)]==
                                                             held[later].to_numpy()),
                    log_loss=log_loss(held[later],probabilities,labels=labels),
                    failure_ap=average_precision_score(held["next_failure"],failure)))
    pd.DataFrame(records).to_csv(out/"markov_reference.csv",index=False)


def run(manifest, out):
    out.mkdir(parents=True, exist_ok=True)
    frames = pd.read_parquet(manifest)
    if frames.groupby("video_id")["role"].nunique().max() != 1:
        raise ValueError("Video crosses split boundary")
    if frames.groupby("video_id").size().max() != 2:
        raise ValueError("Expected one or two observed endpoints")
    frames["time"] = frames["time_raw"].astype(float)
    train = frames["role"].eq("train")
    checkpoint = out / "posture_models.joblib"
    if checkpoint.exists():
        saved = joblib.load(checkpoint)
        scaler, pca, km, gmm = (saved[key] for key in ("scaler", "pca", "kmeans", "gmm"))
        scaled = scaler.transform(frames[JOINTS])
        coordinates = pca.transform(scaled)[:, :4]
    else:
        scaler = StandardScaler().fit(frames.loc[train, JOINTS])
        scaled = scaler.transform(frames[JOINTS])
        pca = PCA().fit(scaled[train])
        coordinates = pca.transform(scaled)[:, :4]
        km = KMeans(n_clusters=6, n_init=5, random_state=42).fit(scaled[train])
        gmm = GaussianMixture(n_components=6, covariance_type="full", random_state=42).fit(coordinates[train])
        joblib.dump(dict(scaler=scaler, pca=pca, kmeans=km, gmm=gmm), checkpoint)
    frames["kmeans"] = km.predict(scaled)
    frames["gmm"] = gmm.predict(coordinates)
    ordered = frames.sort_values(["video_id", "time", "frame_id"])
    complete = ordered[ordered["video_id"].duplicated(keep=False)]
    columns = ["frame_id", "time", "behavior", *JOINTS, "kmeans", "gmm"]
    group = ["video_id", "role"]
    endpoints = complete.groupby(group, sort=False)
    pairs = endpoints.head(1)[group+columns].merge(endpoints.tail(1)[group+columns],
                                                   on=group, suffixes=("_t", "_next"), validate="one_to_one")
    pairs["delta_t_raw"] = pairs["time_next"] - pairs["time_t"]
    if (pairs["delta_t_raw"] <= 0).any():
        raise ValueError("Nonpositive time gap")
    for name in JOINTS:
        pairs[f"delta_{name}"] = pairs[f"{name}_next"] - pairs[f"{name}_t"]
    pairs["gap_bin"] = pd.cut(pairs["delta_t_raw"], [0, 1.5, 1.95, 2.05, 2.25, np.inf]).astype(str)
    pairs["next_failure"] = pairs["behavior_next"].isin(FAILURE)
    pairs["current_failure"] = pairs["behavior_t"].isin(FAILURE)
    pairs["behavior_changed"] = pairs["behavior_t"].ne(pairs["behavior_next"])
    pairs.to_parquet(out / "pairs.parquet", index=False)
    for name in ["behavior", "kmeans", "gmm"]:
        transitions(pairs, f"{name}_t", f"{name}_next", name, out)
    counts = pairs.groupby("role").agg(pairs=("video_id", "size"),
                                      behavior_changed=("behavior_changed", "sum"),
                                      next_failure=("next_failure", "sum"))
    new_failures = pairs[~pairs["current_failure"] & pairs["next_failure"]]
    counts["new_failures"] = new_failures.groupby("role").size().reindex(counts.index, fill_value=0)
    counts.to_csv(out / "pair_counts.csv")
    markov_reference(pairs,out)
    new_failures.groupby(["role", "behavior_t", "behavior_next"]).size().to_csv(out / "new_failure_counts.csv")
    (out / "posture_configuration.json").write_text(json.dumps(
        dict(training_frames=int(train.sum()), kmeans_clusters=6, gmm_components=6,
             gmm_pcs=4, seed=42, explained_variance=pca.explained_variance_ratio_.tolist()), indent=2))
    print(counts.to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.manifest, args.output)
