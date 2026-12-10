"""Matched YOLO development and operating-point scoring on frozen image caches."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from aihub_suction_phase8_product_selection import cohort, confusion, match_all, report
from aihub_suction_phase9 import folds, write_json


class Detection:
    def __init__(self, name, base, work, budget):
        self.semantic = name == "semantic"
        self.name, self.work, self.budget = name, work, budget
        self.p7, self.p8 = base / "suction_phase7", base / "suction_phase8"
        phase8 = json.loads((self.p8/"phase8_selected_manifest.json").read_text())
        self.reference = Path(phase8["product_categories"]["checkpoint"][0] if self.semantic else
                              phase8["display_segmentation"])
        rows, image_dir = cohort(self.p7, self.p8, "development")
        self.names = json.loads((self.p7/"product_taxonomy/dataset.yaml").read_text())["names"]
        screen, confirm = folds(rows.group_id)
        self.rows = {"screen": rows.loc[screen], "confirm": rows.loc[confirm]}
        self.images = image_dir if self.semantic else self.p8/"semantic_expanded/staged_validation/images"
        rows.assign(partition=np.where(screen, "screen", "confirm")).to_parquet(work/"development.parquet")
        phase8_run = self.p8 / ("semantic_expanded" if self.semantic else "segmentation_extended")
        original = json.loads((phase8_run/"dataset.yaml").read_text())
        if self.semantic:
            fit = pd.read_parquet(phase8_run/"train_cohort.parquet")
            fit = fit.sample(frac=1, random_state=9214).copy()
            fit["pass"] = fit.groupby("product_class").cumcount()
            fit = fit.sort_values("pass", kind="stable").head(7600)
            fit_paths = [phase8_run/"images/train"/f"{position:06}.jpg" for position in fit.position]
        else:
            top = Path(original["train"])
            fit = pd.read_parquet(top.parent/"training_cohort.parquet")
            listed = top.read_text().splitlines()
            paths_by_index = {int(Path(s).stem): Path(s) for s in listed}
            fit = fit.loc[fit.position.isin(paths_by_index)].sample(n=8500,random_state=9214)
            fit_paths = [paths_by_index[i] for i in fit.position]
        assert not set(fit.group_id)&set(rows.group_id)
        fit[["sample_id","group_id","position"]].to_parquet(work/"training.parquet",index=False)
        if not all(path.is_file() for path in fit_paths):
            raise FileNotFoundError(f"Missing staged training data for {name}")
        local_images(fit_paths, work, "train", work/"train.txt")
        self.config = {}
        for split, group in self.rows.items():
            listing = work/f"{split}.txt"
            local_images([self.images/f"{i:06}.jpg" for i in group.index], work, split, listing)
            self.config[split] = work/f"{split}.yaml"
            config = dict(path=str(work), train=str(work/"train.txt"), val=str(listing),
                          names=self.names if self.semantic else ["product"])
            write_json(self.config[split],config)
        self.initial = dict(lr=.01 if self.semantic else .003, wd=.0005, optimizer="auto", cosine=False,
                            warmup=3., batch_size=16, resolution=512, box=7.5, cls=.5, dfl=1.5,
                            mosaic=1., mask_ratio=4)
        self.epochs = 2

    def suggest(self, t):
        p = dict(lr=t.suggest_float("lr", 3e-5, .01, log=True), wd=t.suggest_float("wd", 1e-6,.01,log=True),
                 optimizer=t.suggest_categorical("optimizer",["auto","AdamW","SGD"]),
                 cosine=t.suggest_categorical("cosine",[False,True]),
                 warmup=t.suggest_categorical("warmup",[0.,1.,3.]),
                 batch_size=t.suggest_categorical("batch_size",[8,16,32]),
                 resolution=t.suggest_categorical("resolution",[512,640]),
                 box=t.suggest_categorical("box",[5.,7.5,10.]),
                 mosaic=t.suggest_categorical("mosaic",[.25,.6,1.]))
        if self.semantic:
            p.update(cls=t.suggest_categorical("cls",[.5, .8, 1.2]),
                     dfl=t.suggest_categorical("dfl",[1.,1.5,2.]), mask_ratio=4)
        else:
            p.update(cls=.5,dfl=1.5,mask_ratio=t.suggest_categorical("mask_ratio",[2,4]))
        return p

    def evaluate(self, checkpoint, params, split, dest):
        dest.mkdir(parents=True,exist_ok=True)
        self.budget.check(60)
        if self.semantic:
            rows = self.rows[split]
            matched = match_all(rows, predict_boxes(checkpoint, rows, self.images, self.budget), self.names)
            detail, metrics = report(self.names, matched, .25)
            detail.to_csv(dest/"per_product.csv", index=False)
            detail.to_parquet(dest/"per_product.parquet", index=False)
            confusion(self.names, matched, .25).to_csv(dest/"confusion.csv")
            metrics["lowest10"] = float(detail.nsmallest(10,"f1").f1.mean())
        else:
            scores = YOLO(checkpoint).val(data=str(self.config[split]), imgsz=512, batch=16,
                                           workers=2, device=0, plots=False, project=str(dest), name="gpu",exist_ok=True)
            metrics = dict(mask_map=float(scores.seg.map), mask_map50=float(scores.seg.map50),
                           box_map=float(scores.box.map), mask_precision=float(scores.seg.mp),mask_recall=float(scores.seg.mr))
        write_json(dest/"metrics.json",metrics)
        return metrics

    def fit(self, params, seed, epochs, dest, trial):
        model = YOLO(self.reference)
        best_metrics = None
        selected = dest/"selected.pt"
        history = []
        self.budget.check(120)

        def score(engine):
            nonlocal best_metrics
            # Final stock validation invokes this callback a second time.
            epoch = engine.epoch + 1
            if history and history[-1]["epoch"] >= epoch:
                return
            if self.semantic:
                metrics = self.evaluate(engine.last,params,"screen",dest/f"epoch_{epoch}")
                value = metrics["macro_f1"]
            else:
                value = float(engine.metrics["metrics/mAP50-95(M)"])
                metrics = dict(mask_map=value)
            key = "macro_f1" if self.semantic else "mask_map"
            if best_metrics is None or value > best_metrics[key]:
                best_metrics = metrics
                shutil.copy2(engine.last,selected)
            history.append(dict(epoch=epoch,**metrics))
            pd.DataFrame(history).to_csv(dest/"learning_curve.csv",index=False)
            if trial:
                trial.report(value,epoch-1)
                if trial.should_prune():
                    import optuna
                    raise optuna.TrialPruned()

        model.add_callback("on_train_batch_end", lambda _: self.budget.check())
        model.add_callback("on_fit_epoch_end", score)
        model.train(data=str(self.config["screen"]), project=str(dest), name="fit", exist_ok=True,
                    epochs=epochs, patience=2, close_mosaic=0, imgsz=params["resolution"], batch=params["batch_size"],
                    optimizer=params["optimizer"], lr0=params["lr"], weight_decay=params["wd"],
                    cos_lr=params["cosine"], warmup_epochs=params["warmup"], box=params["box"], cls=params["cls"],
                    dfl=params["dfl"], mosaic=params["mosaic"], mask_ratio=params["mask_ratio"],
                    workers=2, seed=seed, amp=True, device=0, plots=False, agnostic_nms=False, cache=False)
        if not self.semantic:
            best_metrics = self.evaluate(selected,params,"screen",dest/"verified")
        return selected,best_metrics


@torch.inference_mode()
def predict_boxes(checkpoint, rows, images, budget, nms=.7, size=512):
    paths = [images / f"{position:06}.jpg" for position in rows.index]
    detector = YOLO(checkpoint)
    out = []
    for k in range(0,len(paths),16):
        budget.check()
        for sample in detector.predict(paths[k:k+16], imgsz=size, device=0, conf=.001,
                                       iou=nms, max_det=100, quantize=16, verbose=False):
            scores = sample.boxes.conf.cpu().numpy()
            order = np.argsort(-scores,kind="stable")
            out.append(dict(position=int(Path(sample.path).stem), boxes=sample.boxes.xyxyn.cpu().numpy()[order].tolist(),
                            labels=sample.boxes.cls.cpu().numpy().astype(int)[order].tolist(),scores=scores[order].tolist()))
    result = pd.DataFrame(out)
    if len(result) != len(rows) or set(result.position) != set(rows.index):
        raise ValueError("Evaluation lost or duplicated scenes")
    return result

def local_images(paths, work, split, listing):
    # Ultralytics stores a label-scan cache next to the labels. Keep it inside this study.
    images, labels = work/"images"/split, work/"labels"/split
    for folder in (images, labels):
        folder.mkdir(parents=True, exist_ok=True)
    for source in paths:
        label = str(source).rsplit("/images/", 1)
        if len(label) != 2:
            raise ValueError(f"Unrecognized YOLO image tree: {source}")
        annotation = Path(label[0], "labels", label[1]).with_suffix(".txt")
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        local_image, local_label = images/source.name, labels/annotation.name
        if not local_image.is_symlink():
            local_image.symlink_to(source)
        if not local_label.is_symlink():
            local_label.symlink_to(annotation)
    listing.write_text("".join(f"{images/path.name}\n" for path in paths))
