"""Check candidate frame conventions without adopting any physical transform."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aihub_suction_data import GraspPoseDataset


def run(root,out):
    frame=pd.read_parquet(out/"manifest.parquet")
    ds=GraspPoseDataset(root,frame,"val")
    records=[]
    for i in np.random.default_rng(51).choice(len(ds),min(180,len(ds)),replace=False):
        sample=ds[int(i)]
        label=sample["label"]
        depth=sample["depth"]
        h,w=depth.shape
        g=label.get("grip_data") or {}
        uv=[(g.get("grip_2d_pose") or {}).get(k) for k in ("x","y")]
        p=[(g.get("grip_3d_pose") or {}).get(k) for k in ("x","y","z")]
        if any(v is None for v in uv+p):
            continue
        u,v=np.rint(uv).astype(int)
        if not 4<=u<w-4 or not 4<=v<h-4:
            continue
        t=label.get("robot_tf") or {}
        r=np.asarray(t.get("rotation_3x3"),float).reshape(3,3)
        d=np.asarray(t.get("translation_3x1"),float)
        k=label["camera_info"]["camera_intrinsic_param"]
        patch=depth[v-4:v+5,u-4:u+5]
        depth_med=np.median(patch[patch>0]) if (patch>0).any() else np.nan
        # Diagnostic pinhole projection. Depth remains in raw codes.
        # Do not infer a metric unit from the smallest residual.
        for mode,point in (("identity",np.asarray(p)),("forward",r@p+d),("inverse",r.T@(p-d))):
            if not np.isfinite(point).all() or point[2]<=1e-9:
                error=np.nan
            else:
                projected=np.asarray([k["fx"]*point[0]/point[2]+k["cx"],k["fy"]*point[1]/point[2]+k["cy"]])
                error=np.linalg.norm(projected-uv)
            records.append(dict(sample_id=sample["sample_id"],mode=mode,projection_residual_pixel=error,
                                depth_raw_median=depth_med,depth_raw_center=int(depth[v,u]),candidate_z=point[2],
                                divisibility_ratio=depth_med/point[2] if point[2]>0 else np.nan,
                                success=label.get("grip_succeed"), rgb_depth_shape_match=sample["rgb"].shape[:2]==depth.shape))
    result=pd.DataFrame(records)
    result.to_parquet(out/"coordinate_hypotheses.parquet",index=False)
    summary=result.groupby("mode").agg(samples=("sample_id","size"),valid_projection=("projection_residual_pixel","count"),
                                      median_residual_px=("projection_residual_pixel","median"),
                                      ratio_median=("divisibility_ratio","median"),ratio_std=("divisibility_ratio","std"))
    summary.to_csv(out/"coordinate_hypotheses.csv")
    print(summary.to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
