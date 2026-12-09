"""Measure score transfer from logged suction points to predicted points."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch

from aihub_suction_3d_probe import read_sample
from aihub_suction_calibration import training_partition
from aihub_suction_data import GraspPoseDataset
from aihub_suction_rgbd_pilot import SuctionPilot
from aihub_suction_surface import neighborhood


def run(data,out):
    surface=pd.read_parquet(out/"surface_features.parquet").query("radius==23").reset_index(drop=True)
    train=surface.loc[surface.role.eq("train")].reset_index(drop=True)
    val=surface.loc[surface.role.eq("val")].set_index("sample_id",verify_integrity=True)
    fitting,_,_=training_partition(train)
    keys=["residual_raw","curvature","neighbors","valid_fraction"]
    head=RandomForestClassifier(n_estimators=96,min_samples_leaf=12,n_jobs=3,random_state=42)
    head.fit(train.iloc[fitting][keys],train.iloc[fitting].success)
    model=SuctionPilot("early").cuda().eval()
    model.load_state_dict(torch.load(out/"rgbd_early.pt",weights_only=True,map_location="cpu")["model"])
    scale=float((out/"rgbd_pilot_preprocessing.txt").read_text().split("=")[1])
    manifest=pd.read_parquet(out/"manifest_linked.parquet")
    ds=GraspPoseDataset(data,manifest.loc[manifest.sample_id.isin(val.index)],"val")
    if set(ds.rows.group_id)&set(train.group_id):
        raise ValueError("Training work groups overlap evaluation")
    if set(ds.rows.sample_id)!=set(val.index):
        raise ValueError("The recorded-point Validation cohort could not be reconstructed")
    records=[]
    for ix in range(len(ds)):
        sample=ds[ix]
        key=sample["sample_id"]
        row=val.loc[key]
        record=dict(sample_id=key,group_id=row.group_id,success=int(row.success),
                    recorded=float(head.predict_proba(val.loc[[key],keys])[0,1]),
                    predicted=np.nan,pixel_distance=np.nan)
        parsed=read_sample(sample)
        if parsed is not None:
            rgb,small,_,pixel,intr,_=parsed
            with torch.inference_mode():
                x=torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
                z=torch.from_numpy(small.astype(np.float32)).cuda()
                _,score=model(x,torch.stack([(z/scale).clamp(0,3),z.gt(0).float()])[None])
                loc=int(score.argmax())
            h,w=sample["depth"].shape
            u,v=int((loc%16+.5)*w/16),int((loc//16+.5)*h/16)
            record["pixel_distance"]=float(np.hypot(u-pixel["x"],v-pixel["y"]))
            estimate=neighborhood(sample["depth"],intr,u,v,23)
            if estimate is not None and np.isfinite(estimate[1:]).all():
                features=pd.DataFrame([estimate[1:]],columns=keys)
                record["predicted"]=float(head.predict_proba(features)[0,1])
        records.append(record)
    ds.store.close()
    detail=pd.DataFrame(records)
    detail.to_parquet(out/"outcome_point_transfer_predictions.parquet",index=False)
    paired=detail.dropna(subset=["predicted"])
    rows=[]
    for key in ("recorded","predicted"):
        y=paired.success
        pred=paired[key]
        rows.append(dict(method=key,total=len(detail),paired=len(paired),prevalence=y.mean(),
                         ap=average_precision_score(y,pred),auc=roc_auc_score(y,pred),
                         brier=brier_score_loss(y,pred),median_pixel_distance=paired.pixel_distance.median(),
                         target="outcome of recorded attempt",provisional_split=True))
    pd.DataFrame(rows).to_csv(out/"outcome_point_transfer.csv",index=False)
    pd.DataFrame(rows).to_parquet(out/"outcome_point_transfer.parquet",index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
