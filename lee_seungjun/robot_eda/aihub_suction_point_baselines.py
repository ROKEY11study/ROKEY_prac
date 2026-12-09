"""Compare suction-point baselines on the same frozen product test cohort."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from aihub_suction_data import ZipMembers
from aihub_suction_mask_fusion import EarlyHead, load_mask_checkpoint, rasterize
from aihub_suction_rgbd_pilot import encoder
from aihub_suction_yolo import polygons


def inputs(bundle, scale):
    r = torch.as_tensor(bundle["rgb"],device="cuda").permute(0,3,1,2).float()/255
    d = torch.as_tensor(bundle["depth"].astype(np.float32),device="cuda")
    z = torch.stack(((d/scale).clamp(0,3),d.gt(0)),dim=1)
    m = torch.as_tensor(bundle["predicted"],device="cuda").float()[:,None]
    return r,z,m


def coordinate_model():
    return nn.Sequential(encoder(6), nn.AdaptiveAvgPool2d((4,4)), nn.Flatten(), nn.Linear(96*16,64),
                         nn.SiLU(), nn.Linear(64,2), nn.Sigmoid())


def train_coordinates(train, test_input, scale, output):
    x = torch.cat(inputs(train,scale),dim=1)
    target = torch.as_tensor(train["uv"],device="cuda").float()
    valid = torch.as_tensor(train["success"] == 1,device="cuda")
    valid &= torch.isfinite(target).all(1) & ((target>=0)&(target<=1)).all(1)
    x,target=x[valid],target[valid]
    values = []
    for seed in (42,43):
        torch.manual_seed(seed)
        model = coordinate_model().cuda()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
        for _ in range(16):
            for ids in torch.randperm(len(x),device="cuda").split(64):
                optimizer.zero_grad(set_to_none=True)
                loss=F.smooth_l1_loss(model(x[ids]),target[ids],beta=.05)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            scores = torch.cat([model(batch) for batch in test_input.split(64)]).cpu().numpy()
        values.append((f"cnn_coordinates_{seed}",scores))
        torch.save(model.state_dict(),output / f"coordinates_{seed}.pt")
    return values


def mask_centroid(mask):
    y,x=np.nonzero(mask)
    return np.array([(x.mean()+.5)/mask.shape[1],(y.mean()+.5)/mask.shape[0]]) if len(x) else np.array([np.nan,np.nan])


def human_masks(root, output, test):
    fields = ["sample_id","label_archive_path","label_archive_member","label_member_id"]
    frame = pd.read_parquet(output / "manifest_rgbd_verified.parquet",columns=fields).set_index("sample_id")
    selection = frame.loc[test["sample_id"]]
    store=ZipMembers(root)
    masks=[]
    try:
        for row, (w,h) in zip(selection.itertuples(),test["dimensions"]):
            label=json.loads(store.read(row.label_archive_path,row.label_member_id,row.label_archive_member))
            masks.append(rasterize((part for region in label.get("human_annotation_grasp",[])
                                    for part in polygons(region.get("annotation_points"))),w,h))
    finally:
        store.close()
    return np.stack(masks)


def run(root, output):
    start=perf_counter()
    source=output / "mask_fusion_verified"
    destination=source / "point_baselines_test"
    destination.mkdir(exist_ok=True)
    train,test=[dict(np.load(source / f"{role}_inputs.npz",allow_pickle=False)) for role in ("train","test")]
    if set(train["group"]) & set(test["group"]):
        raise ValueError("Coordinate training and evaluation contain overlapping groups")
    checkpoint=load_mask_checkpoint(source / "early_predicted_mask_43.pt")
    scale=float(checkpoint["depth_scale"])
    image,depth,mask=inputs(test,scale)
    human=human_masks(root,output,test)
    supplied=np.stack([mask_centroid(x) for x in test["predicted"]])
    choices=[("image_center",np.full_like(test["uv"],.5)),("predicted_product_center",supplied),
             ("annotation_region_center_oracle",np.stack([mask_centroid(x) for x in human]))]
    with torch.inference_mode():
        d=torch.as_tensor(test["depth"].astype(np.float32),device="cuda")[:,None]
        average=lambda x:F.avg_pool2d(x,9,1,4)
        support=average(d.gt(0).float())
        mean=average(d)/support.clamp_min(.01)
        diff=(average(d.square())/support.clamp_min(.01)-mean.square()).clamp_min(0).sqrt()[:,0]
        candidates=mask[:,0].bool() & support[:,0].ge(.85) & d[:,0].gt(0)
        grid=(torch.arange(128,device="cuda")+.5)/128
        yy,xx=torch.meshgrid(grid,grid,indexing="ij")
        uv=torch.stack((xx,yy),dim=-1).reshape(-1,2)
        center=torch.as_tensor(np.nan_to_num(supplied,nan=.5),dtype=torch.float32,device="cuda")
        dist=torch.linalg.vector_norm(uv[None]-center[:,None],dim=-1)
        scores=(diff.flatten(1)/scale+.05*dist).masked_fill(~candidates.flatten(1),torch.inf)
        predicted=uv[scores.argmin(1)].cpu().numpy()
        predicted[~candidates.flatten(1).any(1).cpu().numpy()]=np.nan
        choices.append(("flatness_with_predicted_mask",predicted))
        head=EarlyHead(use_mask=True).cuda().eval()
        head.load_state_dict(checkpoint["model"])
        grid=(torch.arange(16,device="cuda")+.5)/16
        yy,xx=torch.meshgrid(grid,grid,indexing="ij")
        uv=torch.stack((xx,yy),dim=-1).reshape(-1,2)
        heatmaps=torch.cat([head(a,b,c)[1] for a,b,c in zip(image.split(64),depth.split(64),mask.split(64))])
        choices.append(("mask_heatmap_43",uv[heatmaps.argmax(1)].cpu().numpy()))
    choices.extend(train_coordinates(train,torch.cat((image,depth,mask),dim=1),scale,destination))
    successful = (test["success"]==1) & np.isfinite(test["uv"]).all(1)
    scores=[]
    all_predictions=[]
    for mode, prediction in choices:
        available=successful & np.isfinite(prediction).all(1)
        residual=(prediction-test["uv"])*test["dimensions"]
        euclidean=np.linalg.norm(residual,axis=1)
        known_region = available & human.any(axis=(1,2))
        projected=np.clip((np.nan_to_num(prediction)*128).astype(int),0,127)
        inside=human[np.arange(len(human)), projected[:,1], projected[:,0]].astype(bool)
        scores.append(dict(method=mode,successful=int(successful.sum()),evaluated=int(available.sum()),
                           pixel_mae=euclidean[available].mean(),
                           pixel_rmse=np.sqrt(np.square(euclidean[available]).mean()),
                           mae_x=np.abs(residual[available,0]).mean(),mae_y=np.abs(residual[available,1]).mean(),
                           pck20=(euclidean[available]<=20).mean(),pck50=(euclidean[available]<=50).mean(),
                           regions_evaluated=int(known_region.sum()),
                           inside_human_annotation=inside[known_region].mean()))
        all_predictions.append(pd.DataFrame(dict(method=mode,group_id=test["group"],sample_id=test["sample_id"],
                                                 x=prediction[:,0],y=prediction[:,1],
                                                 distance=np.where(available,euclidean,np.nan),
                                                 known_region=known_region,inside_human_annotation=inside)))
    summary=pd.DataFrame(scores)
    summary.to_csv(destination/"point_baselines.csv",index=False)
    summary.to_parquet(destination/"point_baselines.parquet",index=False)
    pd.concat(all_predictions,ignore_index=True).to_parquet(destination/"predictions.parquet",index=False)
    print(summary.to_string(index=False),f"seconds={perf_counter()-start:.2f}",sep="\n",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    run(**vars(parser.parse_args()))
