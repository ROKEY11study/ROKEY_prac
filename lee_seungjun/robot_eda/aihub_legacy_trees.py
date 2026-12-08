"""Refit available scikit-learn baselines using historical model settings."""

import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from aihub_state_pairs import JOINTS


def run(manifest, output):
    frames=pd.read_parquet(manifest)
    train=frames[frames.role.eq("train")]
    output.mkdir(parents=True,exist_ok=True)
    models={
        "tree":DecisionTreeClassifier(min_samples_leaf=5,random_state=42),
        "random_forest":RandomForestClassifier(n_estimators=100,max_depth=18,n_jobs=2,random_state=42),
        "extra_trees":ExtraTreesClassifier(n_estimators=100,max_depth=20,n_jobs=2,random_state=42),
        "hist_boost":HistGradientBoostingClassifier(max_iter=100,early_stopping=False,random_state=42),
    }
    times={}
    for name, model in models.items():
        checkpoint=output/f"{name}.joblib"
        if checkpoint.exists():
            continue
        start=monotonic()
        model.fit(train[JOINTS],train["behavior"])
        with checkpoint.with_suffix(".partial").open("wb") as stream:
            joblib.dump(model,stream)
        checkpoint.with_suffix(".partial").rename(checkpoint)
        times[name]=monotonic()-start
        print(name,times[name],flush=True)
    (output/"finished.json").write_text(json.dumps(dict(train_rows=len(train),seconds=times,seed=42),
                                                    indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.manifest,args.output)
