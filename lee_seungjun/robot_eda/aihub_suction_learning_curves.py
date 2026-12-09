"""Collect epoch metrics from existing and verified product YOLO runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def export(output):
    runs = {
        "pilot_detect": "fit_detect/fit",
        "pilot_segment": "product_yolo_seg/fit",
        "pilot_multiclass": "fit_detect_multiclass/fit",
        "verified_detect": "yolo_verified_detect_seed42/fit",
        "verified_segment": "yolo_verified_segment_seed42/fit",
    }
    tables = {}
    for name, folder in runs.items():
        path = output / folder / "results.csv"
        if path.is_file():
            table = pd.read_csv(path)
            table.columns = table.columns.str.strip()
            tables[name] = table
    if not tables:
        raise FileNotFoundError("No product YOLO results.csv found")
    combined = pd.concat(tables, names=["run", "row"]).reset_index(level="run").reset_index(drop=True)
    combined.to_csv(output / "yolo_learning_curves.csv", index=False)
    combined.to_parquet(output / "yolo_learning_curves.parquet", index=False)

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    panels = (
        ("metrics/mAP50-95(B)", "Box mAP50–95"),
        ("metrics/mAP50-95(M)", "Mask mAP50–95"),
        ("train/box_loss", "Training box loss"),
        ("val/box_loss", "Validation box loss"),
    )
    for axis, (key, title) in zip(axes.flat, panels):
        for name, table in tables.items():
            if key in table:
                axis.plot(table["epoch"], table[key], marker="o", label=name)
        axis.set(title=title, xlabel="Epoch")
        axis.set_xticks(sorted(combined["epoch"].unique()))
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    figure.savefig(figures / "yolo_learning_curves.png", dpi=150)
    plt.close(figure)



def export_size_curve(output):
    rows = []
    for directory in sorted((output / "yolo_verified_scale").glob("train_*pct")):
        log = directory / "fit/results.csv"
        if not log.is_file():
            continue
        table = pd.read_csv(log)
        if len(table) != 3:
            continue
        config = json.loads((directory / "staging.json").read_text())
        end = table.iloc[-1]
        rows.append(dict(size_pct=config["percent"], train_images=config["staged"],
                         validation_images=config["fixed_val"], epochs=int(end["epoch"]),
                         train_seconds=float(end["time"]), box_map=float(end["metrics/mAP50-95(B)"]),
                         mask_map=float(end["metrics/mAP50-95(M)"])))
    if not rows:
        return
    sizes = pd.DataFrame(rows)
    sizes.to_csv(output / "yolo_data_size_curve.csv", index=False)
    sizes.to_parquet(output / "yolo_data_size_curve.parquet", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(sizes.train_images, sizes.box_map, "o-", label="Box mAP50–95")
    axes[0].plot(sizes.train_images, sizes.mask_map, "o-", label="Mask mAP50–95")
    axes[0].set(xlabel="Training images", ylabel="Validation score", xscale="log")
    axes[0].legend()
    axes[1].plot(sizes.train_images, sizes.train_seconds, "o-")
    axes[1].set(xlabel="Training images", ylabel="Training seconds", xscale="log", yscale="log")
    for axis in axes:
        axis.grid(alpha=.25)
    figure.savefig(output / "figures/yolo_data_size_curve.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    export(output)
    export_size_curve(output)
