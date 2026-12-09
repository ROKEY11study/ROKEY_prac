"""Evaluate product boxes from the fixed 100% YOLO11n-seg checkpoint by category."""
import argparse
import json
from pathlib import Path

import pandas as pd

from aihub_suction_taxonomy_evaluate import predict, summarize


def run(previous, output, selected=False):
    baseline = previous / "product_taxonomy"
    work = output / ("segmentation_selected_full" if selected else "segmentation_reference_full")
    work.mkdir(parents=True, exist_ok=True)
    local = work / "held"
    if not local.exists():
        local.symlink_to(baseline / "held", target_is_directory=True)
    names = json.loads((baseline / "dataset.yaml").read_text())["names"]
    cohort = pd.read_parquet(local / "cohort.parquet").set_index("position").query("scored_image")
    if selected:
        checkpoint = Path(json.loads((output / "segmentation_extended/selected.json").read_text())["checkpoint"])
    else:
        manifest = json.loads((previous / "offline_selected_manifest.json").read_text())
        checkpoint = previous / manifest["product_segmentation"]
    kind = "class_agnostic"
    results = predict(work, checkpoint, kind, cohort, names)
    summary = pd.DataFrame([summarize(work, cohort, results, names, kind)])
    summary.to_csv(work / "aggregate.csv", index=False)
    summary.to_parquet(work / "aggregate.parquet", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selected", action="store_true")
    run(**vars(parser.parse_args()))
