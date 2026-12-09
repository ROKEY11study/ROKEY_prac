"""Measure evaluation coverage and domain overlap in a product manifest."""
import argparse
from pathlib import Path

import pandas as pd


def export(manifest, output):
    columns = ["modality", "group_id", "research_split", "product_class",
               "collection_date", "CR_code", "grasp_success"]
    items = pd.read_parquet(manifest, columns=columns)
    items = items.loc[items.modality.eq("product") & items.research_split.ne("quarantine")]
    training = items.loc[items.research_split.eq("train")]
    rows = []
    for field in ["product_class", "collection_date", "CR_code"]:
        observed = set(training[field].dropna())
        for (split, value), group in items.groupby(["research_split", field], dropna=False):
            outcome = group["grasp_success"]
            rows.append({
                "manifest": manifest.name, "axis": field, "split": split, "value": value,
                "seen_in_training": value in observed, "samples": len(group),
                "groups": group["group_id"].nunique(), "successful": int(outcome.eq(1).sum()),
                "failed": int(outcome.eq(0).sum()), "unlabeled": int(outcome.isna().sum()),
            })
    table = pd.DataFrame(rows)
    table.to_csv(output / "product_split_coverage.csv", index=False)
    table.to_parquet(output / "product_split_coverage.parquet", index=False)
    held = table.loc[table.split.eq("holdout") & table.value.notna()]
    print(held.groupby("axis").agg(levels=("value", "size"), levels_seen=("seen_in_training", "sum")))
    print(held.loc[~held.seen_in_training, ["axis", "value", "samples"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))
