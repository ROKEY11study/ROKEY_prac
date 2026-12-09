"""Compare direct coordinates with depth projection in a candidate annotation frame."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from aihub_suction_data import GraspPoseDataset
from aihub_suction_rgbd_pilot import SuctionPilot


def read_sample(sample):
    rgb, depth, label = sample["rgb"], sample["depth"], sample["label"]
    grip = label.get("grip_data") or {}
    pose = grip.get("grip_3d_pose") or {}
    pixel = grip.get("grip_2d_pose") or {}
    intrinsic = (label.get("camera_info") or {}).get("camera_intrinsic_param") or {}
    tf = label.get("robot_tf") or {}
    if any(k not in pose for k in ("x","y","z")) or any(k not in pixel for k in ("x","y")):
        return None
    if any(k not in intrinsic for k in ("fx","fy","cx","cy")) or not tf.get("rotation_3x3") or not tf.get("translation_3x1"):
        return None
    image = np.array(Image.fromarray(rgb).resize((128,128),Image.Resampling.BILINEAR))
    small = np.array(Image.fromarray(depth).resize((128,128),Image.Resampling.NEAREST))
    target = np.array([pose[k] for k in ("x","y","z")],dtype=float)
    if not np.isfinite(target).all() or not np.isfinite([pixel["x"],pixel["y"]]).all():
        return None
    return image,small,target,pixel,intrinsic,tf


def project(depth, uv, intr, tf):
    u,v = uv
    x,y = round(u),round(v)
    if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
        return None
    window = depth[max(0,y-2):y+3,max(0,x-2):x+3]
    valid = window[window>0]
    if not len(valid):
        return None
    z = float(np.median(valid))/1000
    camera = np.array([(u-intr["cx"])*z/intr["fx"],(v-intr["cy"])*z/intr["fy"],z])
    # Empirical convention from a separate coordinate audit. These are annotation units.
    return np.asarray(tf["rotation_3x3"]).reshape(3,3) @ camera + tf["translation_3x1"]


def features(rgb,depth):
    color = rgb.reshape(4,32,4,32,3).mean((1,3)).ravel()/255
    depth = depth.astype(float).reshape(4,32,4,32)
    count = (depth>0).sum((1,3))
    values = depth.sum((1,3))/np.maximum(count,1)
    return color,np.r_[color,values.ravel(),count.ravel()/1024]


def run(data,out,verified=False):
    model_dir = out
    manifest = out / "manifest_linked.parquet"
    if verified:
        manifest = out / "manifest_rgbd_verified.parquet"
        model_dir = out / "rgbd_verified_replay"
        out = out / "geometry_verified_replay"
        out.mkdir(exist_ok=True)
    provisional = not verified
    root=pd.read_parquet(manifest)
    model=SuctionPilot("early").cuda().eval()
    model.load_state_dict(torch.load(model_dir/"rgbd_early.pt",weights_only=True,map_location="cpu")["model"])
    scale=float((model_dir/"rgbd_pilot_preprocessing.txt").read_text().split("=")[1])
    rows={}
    for role,count in (("train",800),("val",240)):
        ds=GraspPoseDataset(data,root,role)
        subset=ds.rows.loc[ds.rows.grasp_success.eq(1)].sample(frac=1,random_state=411).drop_duplicates("group_id").head(count)
        entries=[]
        for position in subset.index:
            sample=ds[position]
            values=read_sample(sample)
            if values is None:
                continue
            rgb,small,target,pixel,intr,tf=values
            color,combined=features(rgb,small)
            result=dict(sample_id=sample["sample_id"],group_id=sample["group_id"],target=target,rgb=color,rgbd=combined)
            if role=="val":
                with torch.inference_mode():
                    image=torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
                    depth=torch.from_numpy(small.astype(np.float32)).cuda()
                    zz=torch.stack([(depth/scale).clamp(0,3),(depth>0).float()])[None]
                    _,heat=model(image,zz)
                h,w=sample["depth"].shape
                idx=int(heat.argmax())
                uv=((idx%16+.5)*w/16,(idx//16+.5)*h/16)
                result["estimated_pixel_depth"]=project(sample["depth"],uv,intr,tf)
                result["logged_pixel_depth_oracle"]=project(sample["depth"],(pixel["x"],pixel["y"]),intr,tf)
            entries.append(result)
        rows[role]=entries
        ds.store.close()
    train,val=rows["train"],rows["val"]
    if {r["group_id"] for r in train}&{r["group_id"] for r in val}:
        raise ValueError("Work groups overlap")
    target=np.stack([r["target"] for r in train])
    for name in ("rgb","rgbd"):
        model=make_pipeline(StandardScaler(),Ridge(alpha=8.)).fit(np.stack([r[name] for r in train]),target)
        for row,score in zip(val, model.predict(np.stack([r[name] for r in val]))):
            row[f"direct_{name}"]=score
    cases=[]
    columns=("direct_rgb","direct_rgbd","estimated_pixel_depth","logged_pixel_depth_oracle")
    common=np.array([all(row[name] is not None for name in columns) for row in val])
    for row,match in zip(val,common):
        for name in columns:
            if row[name] is None:
                continue
            error=row[name]-row["target"]
            cases.append(dict(sample_id=row["sample_id"],group_id=row["group_id"],method=name,
                              common=bool(match),ex=error[0],ey=error[1],ez=error[2],distance=np.linalg.norm(error)))
    detail=pd.DataFrame(cases)
    detail.to_parquet(out/"position_3d_errors.parquet",index=False)
    summary=[]
    for key,sel in (("all_available",detail),("paired_complete",detail.loc[detail.common])):
        for name,part in sel.groupby("method"):
            err=part[["ex","ey","ez"]].to_numpy()
            summary.append(dict(cohort=key,method=name,train=len(train),val_total=len(val),val=len(part),
                                euclidean_mae=part.distance.mean(),euclidean_rmse=np.sqrt(np.square(part.distance).mean()),
                                axis_mae_x=np.abs(err[:,0]).mean(),axis_mae_y=np.abs(err[:,1]).mean(),
                                axis_mae_z=np.abs(err[:,2]).mean(),provisional_split=provisional,
                                units="annotation_coordinate_units"))
    table=pd.DataFrame(summary)
    table.to_csv(out/"position_3d_probe.csv",index=False)
    table.to_parquet(out/"position_3d_probe.parquet",index=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--verified", action="store_true")
    run(**vars(p.parse_args()))
