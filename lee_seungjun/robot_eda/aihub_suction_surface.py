"""Local PCA surface and frame-direction correspondence on RGB-D labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aihub_suction_data import GraspPoseDataset

import _runtime_compat  # Add sibling packages for historical script invocations.
from runtime.geometry import neighbor_points, neighborhood


def run(root,output):
    records=[]
    for role,limit in (("train",900),("val",300)):
        dataset=GraspPoseDataset(root,output/"manifest.parquet",role)
        samples=dataset.rows.sample(frac=1,random_state=42).drop_duplicates("group_id").head(limit)
        for i in samples.index:
            case=dataset[i]
            label=case["label"]
            pose=label["grip_data"]["grip_3d_pose"]
            pos=label["grip_data"]["grip_2d_pose"]
            u,v=int(round(pos["x"])),int(round(pos["y"]))
            h,w=case["depth"].shape
            if not (0<=u<w and 0<=v<h):
                continue
            intr=label["camera_info"]["camera_intrinsic_param"]
            direction=np.array([pose[k] for k in ("roll","pitch","yaw")],float)
            r=np.asarray(label["robot_tf"]["rotation_3x3"]).reshape(3,3)
            for radius in (7,15,23):
                plane=neighborhood(case["depth"],intr,u,v,radius)
                if plane is None:
                    continue
                n,res,curve,count,valid=plane
                cos=float(np.clip(n@(r.T@direction),-1,1))
                direct=float(np.clip(n@direction,-1,1))
                records.append(dict(sample_id=case["sample_id"],group_id=case["group_id"],role=role,radius=radius,
                                    success=label.get("grip_succeed"),nx=n[0],ny=n[1],nz=n[2],
                                    residual_raw=res,curvature=curve,neighbors=count,valid_fraction=valid,
                                    cosine_inverse=cos,cosine_identity=direct,
                                    axis_angle_inverse=np.degrees(np.arccos(abs(cos))),
                                    axis_angle_identity=np.degrees(np.arccos(abs(direct)))))
        dataset.store.close()
    rows=pd.DataFrame(records)
    rows.to_parquet(output/"surface_features.parquet",index=False)
    summary=rows.groupby(["role","radius"])[["axis_angle_inverse","axis_angle_identity","residual_raw"]].median()
    summary.to_csv(output/"surface_summary.csv")
    scores=[]
    for radius in (7,15,23):
        chosen=rows.loc[rows.radius.eq(radius)&rows.success.isin([0,1])]
        fit=chosen.role.eq("train")
        y=chosen.success[~fit]
        for mode,keys in (("surface",["residual_raw","curvature","neighbors","valid_fraction"]),
                          ("surface_with_logged_direction_oracle",["residual_raw","curvature","neighbors","valid_fraction","cosine_inverse"])):
            model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)).fit(chosen.loc[fit,keys],chosen.success[fit])
            pred=model.predict_proba(chosen.loc[~fit,keys])[:,1]
            scores.append(dict(radius=radius,mode=mode,train=int(fit.sum()),val=len(y),
                              ap=average_precision_score(y,pred),roc_auc=roc_auc_score(y,pred),
                              prevalence=float(y.mean())))
    table=pd.DataFrame(scores)
    table.to_csv(output/"surface_outcome_probe.csv",index=False)
    table.to_parquet(output/"surface_outcome_probe.parquet",index=False)
    print(summary.to_string(),flush=True)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
