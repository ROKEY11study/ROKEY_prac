"""Build separate unseen-domain protocols without changing the source split."""
import argparse
from pathlib import Path

import pandas as pd


def export(manifest, output):
    fields = ["CR_code", "collection_date", "product_class"]
    columns = ["sample_id", "modality", "group_id", "research_split", "grasp_success", *fields]
    frames = pd.read_parquet(manifest, columns=columns)
    frames = frames.loc[frames.modality.eq("product") & frames.research_split.ne("quarantine")]
    records = []
    summaries = []
    for field in fields:
        eligible = frames.loc[frames[field].notna()]
        holdout = eligible.loc[eligible.research_split.eq("holdout")]
        support = holdout.groupby(field)["group_id"].nunique()
        # Select by sample availability only. Reserve the largest group for final evaluation.
        chosen = support.sort_index().sort_values(ascending=False, kind="stable").head(2).index
        if len(chosen) != 2:
            raise ValueError(f"Two independent domain levels are required for {field}")
        final, development = chosen
        train = eligible.loc[eligible.research_split.eq("train") & ~eligible[field].isin(chosen)]
        val = holdout.loc[holdout[field].eq(development)]
        test = holdout.loc[holdout[field].eq(final)]
        components = {"train": train, "domain_validation": val, "domain_test": test}
        group_sets = [set(split.group_id) for split in components.values()]
        if sum(map(len, group_sets)) != len(set.union(*group_sets)):
            raise ValueError(f"Work groups overlap for {field}")
        if set(train[field]) & set(chosen):
            raise ValueError(f"Held domain is present in training for {field}")
        for role, split in components.items():
            records.append(split[["sample_id", "group_id", "research_split", field]].rename(
                columns={field: "domain_value"}).assign(axis=field, role=role))
            summaries.append(dict(axis=field, role=role, examples=len(split),
                                  held_final=final, held_development=development,
                                  successful=int(split.grasp_success.eq(1).sum()),
                                  failed=int(split.grasp_success.eq(0).sum()),
                                  unlabeled=int(split.grasp_success.isna().sum())))
    pd.concat(records, ignore_index=True).to_parquet(output / "product_domain_holdout.parquet", index=False)
    report = pd.DataFrame(summaries)
    report.to_csv(output / "product_domain_holdout_summary.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))
