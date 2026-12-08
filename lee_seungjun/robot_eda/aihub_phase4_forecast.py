"""Validation screening for two-observation joint change forecasts."""
import argparse
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from aihub_state_pairs import JOINTS


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(source / "pairs/pairs.parquet")
    roles = {role: pairs.role.eq(role).to_numpy() for role in ("train", "val", "test")}
    q = pairs[[f"{j}_t" for j in JOINTS]].to_numpy()
    gap = pairs[["delta_t_raw"]].to_numpy()
    target = pairs[[f"delta_{j}" for j in JOINTS]].to_numpy()
    fit = roles["train"]
    rows = []
    for use_gap in (False, True):
        x = np.c_[q, gap] if use_gap else q
        scaler = StandardScaler().fit(x[fit])
        z = scaler.transform(x)
        common = dict(n_estimators=72, n_jobs=4, random_state=42)
        configs = {
            "rf_reference": RandomForestRegressor(n_estimators=48, max_depth=16, min_samples_leaf=3,
                                                   n_jobs=4, random_state=42),
            "rf_deeper": RandomForestRegressor(**common, max_depth=24, min_samples_leaf=2),
            "extra_trees": ExtraTreesRegressor(**common, min_samples_leaf=2),
            "hist_gradient_boosting": MultiOutputRegressor(
                HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=63, early_stopping=False, random_state=42)),
        }
        for name, model in configs.items():
            path = output / f"{name}_gap{int(use_gap)}.joblib"
            started = monotonic()
            if path.exists():
                model, elapsed = joblib.load(path)
            else:
                model.fit(z[fit], target[fit])
                elapsed = monotonic() - started
                pending = path.with_suffix(".tmp")
                joblib.dump((model, elapsed), pending, compress=3)
                pending.replace(path)
            val = roles["val"]
            pred = model.predict(z[val])
            rows.append(dict(mode=name, gap=use_gap, role="val", rows=int(val.sum()), seconds=elapsed,
                             rmse=np.sqrt(np.square(target[val] - pred).mean()),
                             mae=mean_absolute_error(target[val], pred)))
        tree = cKDTree(z[fit])
        for k in (9, 17, 33):
            val = roles["val"]
            dist, ids = tree.query(z[val], k=k, workers=2)
            weight = np.reciprocal(np.maximum(dist, 1e-5))
            pred = (target[fit][ids] * weight[..., None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)
            rows.append(dict(mode=f"knn_weighted_{k}", gap=use_gap, role="val", rows=int(val.sum()),
                             rmse=np.sqrt(np.square(target[val] - pred).mean()), mae=mean_absolute_error(target[val], pred)))
        winner = min((row for row in rows if row["gap"] == use_gap), key=lambda row: row["rmse"])
        name = winner["mode"]
        test = roles["test"]
        if name.startswith("knn"):
            k = int(name.rsplit("_", 1)[1])
            dist, ids = tree.query(z[test], k=k, workers=2)
            weight = np.reciprocal(np.maximum(dist, 1e-5))
            pred = (target[fit][ids] * weight[..., None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)
        else:
            model, _ = joblib.load(output / f"{name}_gap{int(use_gap)}.joblib")
            pred = model.predict(z[test])
        joblib.dump(scaler, output / f"scaler_gap{int(use_gap)}.joblib")
        rows.append(dict(mode=name, gap=use_gap, role="historical_test", rows=int(test.sum()),
                         rmse=np.sqrt(np.square(target[test] - pred).mean()), mae=mean_absolute_error(target[test], pred)))
    result = pd.DataFrame(rows)
    result.to_csv(output / "forecast.csv", index=False)
    result.to_parquet(output / "forecast.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
