"""Continue training the fixed 100%-data product mask checkpoint once."""
import argparse
import json
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


def run(previous, output, epochs):
    work = output / "segmentation_extended"
    work.mkdir(exist_ok=True)
    config = work / "dataset.yaml"
    scale = previous / "yolo_verified_scale"
    base = scale / "train_100pct"
    fit = pd.read_parquet(base / "training_cohort.parquet")
    dev = pd.read_parquet(output / "semantic_expanded/val_cohort.parquet")
    if set(fit.group_id) & set(dev.group_id):
        raise ValueError("Segmentation training intersects the development groups")
    staged = output / "semantic_expanded/staged_validation/images"
    images = [staged / f"{i:06}.jpg" for i in dev.position]
    if not all(path.is_file() for path in images):
        raise FileNotFoundError("The shared development image cache is incomplete")
    val = work / "val.txt"
    val.write_text("".join(f"{p}\n" for p in images))
    config.write_text(json.dumps(dict(path=str(work), train=str(base / "train.txt"), val=str(val), names=["product"])))
    original = base / "fit/weights/best.pt"
    rows = []
    for kind, ckpt in (("reference", original), ("extended", work / "fit/weights/best.pt")):
        if kind == "extended" and not (work / "complete.json").exists():
            history = work / "fit/results.csv"
            last = work / "fit/weights/last.pt"
            if last.is_file() and history.is_file() and len(pd.read_csv(history)) < epochs:
                YOLO(last).train(resume=True)
            elif not ckpt.is_file():
                YOLO(original).train(data=str(config), imgsz=512, batch=16, workers=4, task="segment", device=0,
                                     lr0=.003, epochs=epochs, patience=2, seed=42, amp=True,
                                     project=str(work), name="fit", exist_ok=True)
            (work / "complete.json").write_text(json.dumps(dict(epochs=len(pd.read_csv(history)), max_epochs=epochs)))
        scores = YOLO(ckpt).val(data=str(config), imgsz=512, batch=16, workers=4, device=0,
                                plots=False, project=str(work), name=f"development_{kind}", exist_ok=True)
        rows.append(dict(kind=kind, checkpoint=str(ckpt), validation=len(dev), mask_mAP50=scores.seg.map50,
                         mask_mAP50_95=scores.seg.map, box_mAP50_95=scores.box.map,
                         mask_precision=scores.seg.mp, mask_recall=scores.seg.mr, inference_ms=scores.speed["inference"]))
        pd.DataFrame(rows).to_csv(work / "development_metrics.csv", index=False)
    values = pd.DataFrame(rows)
    values.to_parquet(work / "development_metrics.parquet", index=False)
    chosen = values.loc[values.mask_mAP50_95.idxmax()].to_dict()
    (work / "selected.json").write_text(json.dumps(chosen, indent=2)+"\n")
    print(values.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, choices=range(1,31), default=3)
    run(**vars(parser.parse_args()))
