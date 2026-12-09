"""Audit suction labels and sample RGB-D consistency without metric assumptions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from aihub_suction_data import ProductRGBDDataset


def number(v):
    try:
        return float(v)
    except (ValueError,TypeError):
        return np.nan


def run(root,output):
    manifest=output/"manifest.parquet"
    df=pd.read_parquet(manifest)
    product=df.loc[df.modality.eq("product") & df.parse_ok.eq(True)]
    rows=[]
    for item in product.itertuples(index=False):
        grip=json.loads(item.grasp_pose) or {}
        pose=grip.get("grip_3d_pose") or {}
        pix=grip.get("grip_2d_pose") or {}
        tf=json.loads(item.robot_tf) or {}
        rotation=np.asarray(tf.get("rotation_3x3") or [],dtype=float)
        if rotation.size==9:
            transform=rotation.reshape(3,3)
            det=float(np.linalg.det(transform))
            ortho=float(np.linalg.norm(transform.T@transform-np.eye(3)))
        else:
            det=ortho=np.nan
        intr=json.loads(item.intrinsics) if isinstance(item.intrinsics,str) else {}
        angle=np.asarray([number(pose.get(k)) for k in ("roll","pitch","yaw")])
        xyz=[number(pose.get(k)) for k in ("x","y","z")]
        rows.append(dict(sample_id=item.sample_id,product_class=item.product_class,split=item.research_split,
                         grasp_success=item.grasp_success,box_type=item.box_type,object_count=item.object_count,
                         camera_id=item.camera_id,CR_code=item.CR_code,collection_date=item.collection_date,
                         u=number(pix.get("x")),v=number(pix.get("y")),x=xyz[0],y=xyz[1],z=xyz[2],
                         roll=angle[0],pitch=angle[1],yaw=angle[2],direction_norm=np.linalg.norm(angle),
                         det=det,orthogonality_error=ortho,codx=number(intr.get("codx")),
                         fx=number(intr.get("fx")),fy=number(intr.get("fy")),
                         cx=number(intr.get("cx")),cy=number(intr.get("cy")),
                         annotated_regions=len(json.loads(item.grasp_regions) or [])))
    table=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan)
    table.to_parquet(output/"geometry_labels.parquet",index=False)
    robot=df.loc[df.modality.eq("robot") & df.parse_ok.eq(True)]
    for key in ("robot_tf","chessboard_tf"):
        matrices=[]
        for bundle in robot[key]:
            values=json.loads(bundle) or {}
            matrices.extend(v for v in values.values() if isinstance(v,list) and len(v)==16)
        if matrices:
            stack=np.asarray(matrices,dtype=np.float64).reshape(-1,4,4)
            r=stack[:,:3,:3]
            pd.DataFrame(dict(det=np.linalg.det(r),ortho=np.linalg.norm(r.transpose(0,2,1)@r-np.eye(3),axis=(1,2)),
                              last_row_error=np.abs(stack[:,3,:]-[0,0,0,1]).max(1))).describe().to_csv(output/f"{key}_audit.csv")
    table.groupby(["split","product_class","grasp_success"],dropna=False).size().rename("samples").reset_index().to_csv(
        output/"product_class_success.csv",index=False)
    sample_rows=[]
    control=[]
    for role in ("train","val","test","holdout"):
        ds=ProductRGBDDataset(root,df,role)
        if not len(ds):
            continue
        take=np.random.default_rng(42).choice(len(ds),min(96,len(ds)),replace=False)
        for i in take:
            try:
                val=ds[int(i)]
                depth=val["depth"]
                valid=depth>0
                sample_rows.append(dict(sample_id=val["sample_id"],split=role,depth_dtype=str(depth.dtype),
                                        rgb_width=val["rgb"].shape[1],depth_width=depth.shape[1],
                                        rgb_height=val["rgb"].shape[0],depth_height=depth.shape[0],
                                        invalid_fraction=1-valid.mean(),
                                        median_raw=np.median(depth[valid]) if valid.any() else np.nan,error=None))
            except (OSError,ValueError) as e:
                sample_rows.append(dict(sample_id=ds.rows.sample_id.iat[i],split=role,error=str(e)))
        ds.store.close()
    for workers in (0,4):
        ds=ProductRGBDDataset(root,df,"train",size=128)
        ds.rows=ds.rows.sample(n=min(384,len(ds)),random_state=42).sort_values(["rgb_archive_path","rgb_member_id"])
        start=perf_counter()
        loader=DataLoader(ds,batch_size=32,num_workers=workers,
                          **(dict(prefetch_factor=2,persistent_workers=True) if workers else {}))
        count=sum(len(batch["sample_id"]) for batch in loader)
        seconds=perf_counter()-start
        control.append(dict(workers=workers,batch=32,rows=count,seconds=seconds,samples_per_second=count/seconds))
        del loader
        ds.store.close()
    pd.DataFrame(sample_rows).to_csv(output/"rgbd_sample_audit.csv",index=False)
    pd.DataFrame(control).to_csv(output/"loader_benchmark.csv",index=False)
    print(table[["direction_norm","det","orthogonality_error","codx"]].describe().to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    run(**vars(parser.parse_args()))
