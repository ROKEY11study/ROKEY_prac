"""Measure 198-category instance-mask precision, recall, F1 and AP for a fixed segmenter."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from aihub_suction_taxonomy_evaluate import IOU_LEVELS, ap_by_class, greedy_matches, rates


def truth_overlap(result, label_path):
    h, w = result.orig_shape
    masks = []
    for row in label_path.read_text().splitlines():
        vertices = np.fromstring(row, sep=" ")[1:].reshape(-1, 2)
        mask = np.zeros((h,w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(vertices*[w-1,h-1]).astype(np.int32)], 1)
        masks.append(mask)
    if result.masks is None:
        return np.zeros((0,len(masks))), len(masks)
    detected = result.masks.data.flatten(1).float()
    target = torch.as_tensor(np.stack(masks), device=detected.device).flatten(1).float()
    intersection = detected @ target.T
    union = detected.sum(1,keepdim=True) + target.sum(1) - intersection
    return (intersection/union.clamp_min(1)).cpu().numpy(), len(masks)


def run(previous, output, selected=False):
    source = previous / "product_taxonomy/held"
    cohort = pd.read_parquet(source / "cohort.parquet").query("scored_image").set_index("position")
    name = "mask_selected_full" if selected else "mask_reference_full"
    work = output / name
    work.mkdir(exist_ok=True)
    checkpoint = (json.loads((output / "segmentation_extended/selected.json").read_text())["checkpoint"] if selected
                  else json.loads((previous / "offline_selected_manifest.json").read_text())["product_segmentation"])
    model = YOLO(checkpoint)
    sources = [source / "images" / f"{i:06}.jpg" for i in cohort.index]
    data = {product: [] for product in cohort.product_class.unique()}
    truth = {product: 0 for product in data}
    for i in range(0,len(sources),4):
        outputs = model.predict(sources[i:i+4], imgsz=512, conf=.001, max_det=100, retina_masks=True, device=0,
                                quantize=16, verbose=False)
        for result in outputs:
            stem = Path(result.path).stem
            product = cohort.loc[int(stem),"product_class"]
            overlap, observed = truth_overlap(result, source / "labels" / f"{stem}.txt")
            confidence = result.boxes.conf.cpu().numpy()
            order = np.argsort(-confidence, kind="stable")
            by_iou = np.column_stack([greedy_matches(overlap[order], level)>=0 for level in IOU_LEVELS])
            data[product].append((by_iou, confidence[order]))
            truth[product] += observed
        if (i+4) % 1200 == 0:
            print(f"{name}: {i+4}/{len(sources)}", flush=True)
    report = []
    for product, samples in data.items():
        correct = np.concatenate([value[0] for value in samples])
        score = np.concatenate([value[1] for value in samples])
        real = truth[product]
        active = score >= .25
        tp = int(correct[active, 0].sum())
        fp, fn = int(active.sum())-tp, real-tp
        ap = ap_by_class(correct, score, real)
        report.append(dict(product=product, images=len(samples), objects=real, tp=tp, fp=fp, fn=fn,
                           **rates(tp,fp,fn), ap50=ap[0], ap50_95=ap.mean()))
    table = pd.DataFrame(report).sort_values("product")
    if len(table) != 198 or table.images.sum() != len(cohort):
        raise ValueError("The 198-category instance-mask audit is incomplete")
    table.to_csv(work / "mask_per_product.csv", index=False)
    table.to_parquet(work / "mask_per_product.parquet", index=False)
    overall = pd.DataFrame([dict(classes=len(table), images=table.images.sum(), objects=table.objects.sum(),
                                 micro_f1=rates(table.tp.sum(),table.fp.sum(),table.fn.sum())["f1"],
                                 macro_f1=table.f1.mean(), weighted_f1=np.average(table.f1,weights=table.objects),
                                 mean_class_ap50=table.ap50.mean(), mean_class_ap50_95=table.ap50_95.mean())])
    overall.to_csv(work / "metrics.csv", index=False)
    overall.to_parquet(work / "metrics.parquet", index=False)
    print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selected", action="store_true")
    run(**vars(parser.parse_args()))
