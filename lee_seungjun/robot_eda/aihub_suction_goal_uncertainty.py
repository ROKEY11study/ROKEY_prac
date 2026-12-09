"""Paired work-group ablation intervals for the offline goal probe."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(output):
    errors = pd.read_parquet(output / "offline_goal_group_errors.parquet")
    scores = errors.pivot(index="group_id", columns=["model", "mode"], values="mse")
    if scores.isna().any().any():
        raise ValueError("Each method must evaluate the same work groups")
    draws = np.random.default_rng(42).integers(0, len(scores), size=(3000, len(scores)))
    rows = []
    for model in scores.columns.get_level_values("model").unique():
        baseline = scores[model, "joint"].to_numpy()
        for mode in ("joint_rgb", "joint_rgbd"):
            candidate = scores[model, mode].to_numpy()
            delta = np.sqrt(baseline[draws].mean(axis=1)) - np.sqrt(candidate[draws].mean(axis=1))
            lo, hi = np.quantile(delta, [0.025, 0.975])
            rows.append(dict(model=model, mode=mode, groups=len(scores),
                             rmse_reduction=np.sqrt(baseline.mean()) - np.sqrt(candidate.mean()),
                             ci95_low=lo, ci95_high=hi))
    table = pd.DataFrame(rows)
    table.to_csv(output / "offline_goal_ablation_bootstrap.csv", index=False)
    table.to_parquet(output / "offline_goal_ablation_bootstrap.parquet", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
