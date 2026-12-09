"""Test transfer to product domains omitted from YOLO training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

from aihub_suction_yolo_holdout import foreground_metrics
from aihub_suction_yolo_scale import stage_archive


def stage(root, subset, target):
    for folder in ("images", "labels"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    subset = subset.reset_index(drop=True).assign(position=np.arange(len(subset)))
    with ThreadPoolExecutor(3) as executor:
        jobs = [executor.submit(stage_archive, root, target, archive, rows)
                for archive, rows in subset.groupby("rgb_archive_path")]
        complete = {index for job in jobs for index in job.result()}
    ready = subset.loc[subset.position.isin(complete)]
    ready.drop(columns="objects").to_parquet(target / "cohort.parquet", index=False)
    return [target / "images" / f"{index:06}.jpg" for index in ready.position]


def write_list(path, values):
    path.write_text("".join(f"{value}\n" for value in values))


def run(root, output, pretrained):
    scale = output / "yolo_verified_scale"
    pool = pd.read_parquet(scale / "train_100pct/training_cohort.parquet")
    budget = len(pd.read_parquet(scale / "train_005pct/training_cohort.parquet"))
    shared = scale / "shared_train/images"
    main = output / "yolo_domain_verified"
    main.mkdir(exist_ok=True)
    key = ["sample_id","group_id"]
    manifest = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=[
        *key, "width","height","objects","rgb_archive_path","rgb_member_id","rgb_archive_member",
        "product_class","CR_code","collection_date"])
    protocol = pd.read_parquet(output / "domain_protocol_verified/product_domain_holdout.parquet")
    base = scale / "train_005pct/fit/weights/best.pt"
    results = []
    comparisons = []
    for axis, block in protocol.groupby("axis"):
        target = main / axis
        target.mkdir(exist_ok=True)
        fit = pool.merge(block.loc[block.role.eq("train"),key],on=key,validate="one_to_one").head(budget)
        development = block.loc[block.role.eq("domain_validation")].sample(
            n=min(300,block.role.eq("domain_validation").sum()),random_state=42)
        held = block.loc[block.role.eq("domain_test")].sample(
            n=min(300,block.role.eq("domain_test").sum()),random_state=42)
        excluded=set(development.domain_value) | set(held.domain_value)
        train_attributes=fit.merge(manifest[[*key,axis]],on=key,validate="one_to_one")[axis]
        if len(fit)!=budget or set(train_attributes)&excluded or set(fit.group_id)&set(held.group_id):
            raise ValueError(f"Invalid {axis} omission protocol")
        train_images = [shared / f"{i:06}.jpg" for i in fit.position]
        if not all(path.is_file() for path in train_images):
            raise FileNotFoundError(f"Shared training cache is incomplete for {axis}")
        development_images = stage(root, development.merge(manifest,on=key,validate="one_to_one"),target/"dev")
        if not development_images:
            raise ValueError(f"No staged development labels: {axis}")
        train_list,dev_list = target/"train.txt",target/"dev.txt"
        write_list(train_list,train_images)
        write_list(dev_list,development_images)
        config = target/"dataset.yaml"
        config.write_text(json.dumps(dict(path=str(target),train=str(train_list),val=str(dev_list),
                                          names=["product"])))
        checkpoint = target/"fit/weights/best.pt"
        if not checkpoint.is_file():
            print(f"{axis}: training {len(fit)} groups without {sorted(excluded)}",flush=True)
            YOLO(pretrained).train(data=str(config),task="segment",epochs=3,imgsz=512,batch=16,workers=2,
                                    seed=42,amp=True,plots=False,project=str(target),name="fit",exist_ok=True,
                                    device=0)
        test_images = stage(root,held.merge(manifest,on=key,validate="one_to_one"),target/"test")
        test_config = target/"test.yaml"
        test_config.write_text(json.dumps(dict(path=str(target),train=str(train_list),val="test/images",
                                               names=["product"])))
        pixel = {}
        for name, weights in (("seen_domain_control",base),("withheld_domain",checkpoint)):
            model=YOLO(weights)
            scores=model.val(data=str(test_config),split="val",imgsz=512,batch=16,workers=2,plots=False,
                             device=0,project=str(target),name=name,exist_ok=True)
            diagnostics=target/name
            diagnostics.mkdir(exist_ok=True)
            fg=foreground_metrics(model,test_images,diagnostics)
            results.append(dict(axis=axis,domain=held.domain_value.iloc[0],model=name,train=len(fit),
                                held_groups=len(test_images),**fg,
                                **{key:float(value) for key,value in scores.results_dict.items()}))
            pixel[name]=pd.read_parquet(diagnostics/"foreground_scores.parquet").set_index("file").mask_iou
        gap=(pixel["withheld_domain"]-pixel["seen_domain_control"]).to_numpy()
        draws=np.random.default_rng(42).integers(0,len(gap),size=(3000,len(gap)))
        lo,hi=np.quantile(gap[draws].mean(1),[.025,.975])
        comparisons.append(dict(axis=axis,groups=len(gap),withheld_minus_seen_iou=gap.mean(),
                                ci95_low=lo,ci95_high=hi))
        table=pd.DataFrame(results)
        table.to_csv(main/"held_domain_segmentation.csv",index=False)
        table.to_parquet(main/"held_domain_segmentation.parquet",index=False)
        pd.DataFrame(comparisons).to_csv(main/"held_domain_iou_bootstrap.csv",index=False)
        print(table.tail(2).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("root","output","pretrained"):
        parser.add_argument(field,type=Path)
    run(**vars(parser.parse_args()))
