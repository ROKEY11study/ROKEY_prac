"""Fit a joint-plus-vision residual on out-of-fold forest forecasts."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from aihub_fusion_followup import load_rgb
from aihub_state_pairs import JOINTS


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source / "full_data/frames.parquet")
    pair = pd.read_parquet(source / "pairs/pairs.parquet")
    rgb = load_rgb(source, frame)
    by_id = pd.Series(np.arange(len(frame)), index=frame.frame_id)
    visual = rgb[pair.frame_id_t.map(by_id)]
    train = pair.role.eq("train").to_numpy()
    val = pair.role.eq("val").to_numpy()
    test = pair.role.eq("test").to_numpy()
    target = pair[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    q = pair[[f"{j}_t" for j in JOINTS]].to_numpy(np.float32)
    pca = PCA(n_components=32, random_state=42, svd_solver="randomized").fit(visual[train])
    visual = pca.transform(visual)
    group = pair.loc[train, "video_id"]
    rows = []
    for gap in (False, True):
        path = output / f"gap{int(gap)}.joblib"
        x = np.c_[q, pair.delta_t_raw.to_numpy(np.float32)] if gap else q
        if path.exists():
            forest, scaler, correction, residual = joblib.load(path)
        else:
            train_x, train_y = x[train], target[train]
            oof = np.empty_like(train_y)
            config = dict(n_estimators=48, max_depth=16, min_samples_leaf=3, n_jobs=4, random_state=42)
            for fit, hold in GroupKFold(4).split(train_x, groups=group):
                model = RandomForestRegressor(**config).fit(train_x[fit], train_y[fit])
                oof[hold] = model.predict(train_x[hold])
            forest = RandomForestRegressor(**config).fit(train_x, train_y)
            features = np.c_[train_x, visual[train], oof]
            scaler = StandardScaler().fit(features)
            residual = StandardScaler().fit(train_y - oof)
            correction = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=30, random_state=42,
                                      batch_size=512, tol=0.).fit(scaler.transform(features),
                                                                residual.transform(train_y-oof))
            pending = path.with_suffix(".tmp")
            joblib.dump((forest, scaler, correction, residual), pending, compress=3)
            pending.replace(path)
        baseline = forest.predict(x[val])
        delta = residual.inverse_transform(correction.predict(scaler.transform(np.c_[x[val], visual[val], baseline])))
        for name, guess in (("rf_oof_reference", baseline), ("rf_cnn_residual", baseline+delta)):
            rows.append(dict(mode=name, gap=gap, role="val", rows=int(val.sum()),
                             rmse=np.sqrt(np.square(target[val]-guess).mean())))
        winner = min(rows[-2:], key=lambda row: row["rmse"])["mode"]
        baseline_test = forest.predict(x[test])
        forecast = baseline_test
        if winner == "rf_cnn_residual":
            test_inputs = scaler.transform(np.c_[x[test], visual[test], baseline_test])
            forecast = baseline_test + residual.inverse_transform(correction.predict(test_inputs))
        rows.append(dict(mode=winner, gap=gap, role="historical_test", rows=int(test.sum()),
                         rmse=np.sqrt(np.square(target[test]-forecast).mean())))
    joblib.dump(pca, output / "pca.joblib")
    result = pd.DataFrame(rows)
    result.to_csv(output / "residual.csv", index=False)
    result.to_parquet(output / "residual.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
