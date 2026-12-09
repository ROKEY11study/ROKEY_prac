"""Compare image regression and geometry for annotated suction directions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from aihub_suction_3d_probe import read_sample
from aihub_suction_data import GraspPoseDataset
from aihub_suction_rgbd_pilot import SuctionPilot
from aihub_suction_surface import neighborhood


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-10)


def run(data, output, verified=False):
    model_dir = output
    manifest = output / "manifest_linked.parquet"
    if verified:
        manifest = output / "manifest_rgbd_verified.parquet"
        model_dir = output / "rgbd_verified_replay"
        output = output / "geometry_verified_replay"
        output.mkdir(exist_ok=True)
    provisional = not verified
    frame=pd.read_parquet(manifest)
    state=torch.load(model_dir/"rgbd_early.pt",weights_only=True,map_location="cpu")
    model=SuctionPilot("early").cuda().eval()
    model.load_state_dict(state["model"])
    scale=float((model_dir/"rgbd_pilot_preprocessing.txt").read_text().split("=")[1])
    split={}
    for role,budget in (("train",480),("val",180)):
        ds=GraspPoseDataset(data,frame,role)
        candidates=ds.rows.loc[ds.rows.grasp_success.eq(1)]
        sample=candidates.sample(frac=1,random_state=217).drop_duplicates("group_id").head(budget)
        data_rows=[]
        for i in sample.index:
            item=ds[i]
            parsed=read_sample(item)
            if parsed is None:
                continue
            rgb,small,_,pix,intr,tf=parsed
            target=item["label"]["grip_data"]["grip_3d_pose"]
            direction=np.asarray([target.get(k,np.nan) for k in ("roll","pitch","yaw")],float)
            if not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-8:
                continue
            rotation=np.asarray(tf["rotation_3x3"]).reshape(3,3)
            camera_reference=unit(rotation.T @ direction)
            with torch.inference_mode():
                x=torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
                z=torch.from_numpy(small.astype(np.float32)).cuda()
                encoded=model.first(torch.cat([x,torch.stack([(z/scale).clamp(0,3),z.gt(0).float()])[None]],dim=1))
                idx=int(model.region(encoded).flatten().argmax())
                embedding=encoded.mean((2,3))[0].cpu().numpy()
            depth=item["depth"]
            h,w=depth.shape
            u,v=int((idx%16+.5)*w/16),int((idx//16+.5)*h/16)
            plane=neighborhood(depth,intr,u,v,15)
            oracle=neighborhood(depth,intr,round(pix["x"]),round(pix["y"]),15)
            if plane is None or oracle is None:
                continue
            data_rows.append(dict(sample_id=item["sample_id"],group_id=item["group_id"],
                                  target=camera_reference,normal=plane[0],oracle=oracle[0],rgbd=embedding,
                                  product=ds.rows.product_class.iat[i],cr=ds.rows.CR_code.iat[i]))
        ds.store.close()
        split[role]=data_rows
    train,val=split["train"],split["val"]
    if {r["group_id"] for r in train}&{r["group_id"] for r in val}:
        raise ValueError("Work groups overlap")
    def stack(rows,key):
        return np.stack([r[key] for r in rows])
    target=stack(train,"target")
    base=stack(train,"normal")
    orientation=1 if (target*base).sum()>=0 else -1
    base=base*orientation
    val_base=stack(val,"normal")*orientation
    x=stack(train,"rgbd")
    z=stack(val,"rgbd")
    def ridge(a,b,c):
        return make_pipeline(StandardScaler(),Ridge(alpha=8)).fit(a,b).predict(c)
    methods=dict(predicted_point_pca=val_base,logged_point_pca_oracle=stack(val,"oracle")*orientation,
                 image_feature_regression=ridge(x,target,z),
                 predicted_point_pca_plus_feature_residual=val_base+
                 ridge(np.c_[x,base],target-base,np.c_[z,val_base]))
    expected=stack(val,"target")
    rows=[]
    for name,vector in methods.items():
        cosine=np.clip((unit(vector)*expected).sum(axis=1),-1,1)
        for case,cos in zip(val,cosine):
            rows.append(dict(method=name,sample_id=case["sample_id"],group=case["group_id"],
                             product=case["product"],cr=case["cr"],cosine=cos,
                             angle_deg=np.degrees(np.arccos(cos)),axis_angle_deg=np.degrees(np.arccos(abs(cos)))))
    details=pd.DataFrame(rows)
    details.to_parquet(output/"direction_errors.parquet",index=False)
    summary=details.groupby("method").agg(val=("cosine","size"),mean_cosine=("cosine","mean"),
        mean_angle_deg=("angle_deg","mean"),median_axis_angle_deg=("axis_angle_deg","median")).reset_index()
    summary=summary.assign(train=len(train),provisional_split=provisional,
                           convention="angular similarity to annotated vector under candidate rotation")
    summary.to_csv(output/"direction_probe.csv",index=False)
    summary.to_parquet(output/"direction_probe.parquet",index=False)
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--verified", action="store_true")
    run(**vars(p.parse_args()))
