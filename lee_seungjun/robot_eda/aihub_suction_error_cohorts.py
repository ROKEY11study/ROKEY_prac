"""Summarize held pilot geometry errors by product and CR code."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def export(output):
    metadata = pd.read_parquet(
        output / "manifest_linked.parquet",
        columns=["sample_id", "product_class", "CR_code", "research_split"],
    )
    results = []
    studies = [
        ("position_3d_errors", "distance", "annotation_coordinate"),
        ("direction_errors", "angle_deg", "degree_between_vectors"),
    ]
    for filename, column, unit in studies:
        scores = pd.read_parquet(output / f"{filename}.parquet")
        if "common" in scores:
            scores = scores.loc[scores["common"]]
        scores = scores.merge(metadata, on="sample_id", validate="many_to_one")
        if not scores["research_split"].eq("val").all():
            raise ValueError("Expected the same provisional validation split")
        counts = scores.groupby("sample_id")["method"].nunique()
        if not counts.eq(scores["method"].nunique()).all():
            raise ValueError("Methods have different evaluation samples")
        for attribute in ["product_class", "CR_code"]:
            for (cohort, method), group in scores.groupby([attribute, "method"], dropna=False):
                values = group[column].to_numpy()
                results.append({
                    "study": filename, "attribute": attribute, "cohort": cohort, "method": method,
                    "unit": unit, "count": len(values), "mean": values.mean(),
                    "rmse": np.sqrt(np.mean(values ** 2)), "median": np.median(values),
                    "p95": np.quantile(values, 0.95),
                })
    table = pd.DataFrame(results)
    table.to_csv(output / "geometry_error_cohorts.csv", index=False)
    table.to_parquet(output / "geometry_error_cohorts.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
