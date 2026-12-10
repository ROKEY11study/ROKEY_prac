"""Summarize the locked detections by object area, occlusion and packaging."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aihub_suction_phase8_product_selection import cohort
from aihub_suction_taxonomy_evaluate import greedy_matches, pairwise_iou, rates, truth_for_scene


def run(previous, output, *, reference="phase7_multiclass", reference_confidence=.25, source_output=None):
    root = output / "product_selection"
    winning = json.loads((root / "selected.json").read_text())
    rows, _ = cohort(previous, source_output or output, "holdout")
    names = json.loads((previous / "product_taxonomy/dataset.yaml").read_text())["names"]
    classes = dict(zip(names, range(len(names))))
    methods = [(reference, reference_confidence), (winning["method"], winning["confidence"])]
    methods = list(dict.fromkeys(methods))
    all_scores = []
    all_recall = []
    details = []
    for method, confidence in methods:
        predictions = pd.read_parquet(root / "holdout" / f"{method}_predictions.parquet").set_index("position")
        objects, scenes = [], []
        for row in rows.join(predictions, validate="one_to_one").itertuples():
            boxes, target, packages, indices = truth_for_scene(row, classes)
            score = np.asarray(row.scores, dtype=float)
            good = score >= confidence
            guesses = np.asarray(row.labels, dtype=int)[good]
            inferred = np.stack(row.boxes)[good] if len(row.boxes) else np.empty((0,4))
            overlaps = pairwise_iou(inferred, boxes) * (guesses[:, None] == target[None, :])
            match = greedy_matches(overlaps, .50)
            hits = np.isin(np.arange(len(target)), match[match>=0])
            widths = np.maximum(boxes[:, 2:]-boxes[:, :2],0)
            area = widths.prod(1)
            small = np.where(area < .01, "below_1pct", np.where(area < .05, "1_to_5pct", "at_least_5pct"))
            occlusions = []
            content = json.loads(row.objects)
            for i in indices:
                properties = {p["name"].casefold(): p.get("value") for p in content[i].get("object_properties") or []}
                occlusions.append(properties.get("occlusion", "unknown"))
            for area_class, occlusion, package, hit in zip(small, occlusions, packages, hits):
                objects.append(dict(area=area_class, occlusion=str(occlusion), packaging=package, detected=hit))
            counts = {"tp": int(hits.sum()), "fp": int(good.sum()-hits.sum()), "fn": int((~hits).sum())}
            scenes.append(dict(group_id=row.group_id, product=names[target[0]],
                area=small[0] if len(set(small))==1 else "mixed",
                occlusion=str(occlusions[0]) if len(set(occlusions))==1 else "mixed",
                packaging=packages[0] if len(set(packages))==1 else "mixed", **counts))
        image = pd.DataFrame(scenes)
        detail = pd.DataFrame(objects)
        details.append(image.assign(method=method, confidence=confidence))
        for field in ("area", "occlusion", "packaging"):
            for label, part in image.groupby(field, dropna=False):
                count = int(part.tp.sum()), int(part.fp.sum()), int(part.fn.sum())
                all_scores.append(dict(method=method, confidence=confidence, attribute=field, value=label, scenes=len(part),
                    tp=count[0], fp=count[1], fn=count[2], **rates(*count)))
            for label, objs in detail.groupby(field, dropna=False):
                all_recall.append(dict(method=method, confidence=confidence, attribute=field, value=label,
                                       objects=len(objs), recall=objs.detected.mean()))
    joined = pd.concat(details, ignore_index=True)
    folder = root / "holdout"
    joined.to_parquet(folder / "cohort_scene_counts.parquet", index=False)
    for label, result in (("cohort_scene_f1", all_scores), ("cohort_object_recall", all_recall)):
        frame = pd.DataFrame(result)
        frame.to_csv(folder / f"{label}.csv", index=False)
        frame.to_parquet(folder / f"{label}.parquet", index=False)
    print(f"Audit saved for {len(rows)} unique held scenes and {len(methods)} fixed operating points", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
