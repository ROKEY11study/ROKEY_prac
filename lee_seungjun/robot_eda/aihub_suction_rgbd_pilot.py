"""Matched RGB/depth suction annotation pilots on video-disjoint samples."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from aihub_suction_data import ProductRGBDDataset


class PilotDataset(ProductRGBDDataset):
    def __getitem__(self,index):
        data=super().__getitem__(index)
        row=self.rows.iloc[index]
        return (data["rgb"],data["depth"].astype(np.int32),np.float32(row.grasp_success),np.float32([row.u,row.v]),
                np.asarray([row.rgb_width,row.rgb_height],np.float32))


def encoder(channels):
    return nn.Sequential(nn.Conv2d(channels,32,5,2,2),nn.BatchNorm2d(32),nn.SiLU(),
                         nn.Conv2d(32,64,3,2,1),nn.BatchNorm2d(64),nn.SiLU(),
                         nn.Conv2d(64,96,3,2,1),nn.BatchNorm2d(96),nn.SiLU())


class SuctionPilot(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.first=encoder({"rgb":3,"depth":2,"early":5,"dual":3}[kind])
        self.second=encoder(2) if kind=="dual" else None
        features=192 if self.second else 96
        self.region=nn.Conv2d(features,1,1)
        self.success=nn.Linear(features,1)

    def forward(self,rgb,depth):
        if self.kind=="rgb":
            features=self.first(rgb)
        elif self.kind=="depth":
            features=self.first(depth)
        elif self.kind=="early":
            features=self.first(torch.cat([rgb,depth],dim=1))
        else:
            features=torch.cat([self.first(rgb),self.second(depth)],1)
        return self.success(features.mean((2,3))).squeeze(1),self.region(features).flatten(1)


def run(root,out,epochs,manifest=None):
    base = out
    if manifest is not None:
        out = base / "rgbd_verified_replay"
        out.mkdir(exist_ok=True)
    manifest=pd.read_parquet(manifest or base/"manifest.parquet")
    geom=pd.read_parquet(base/"geometry_labels.parquet",columns=["sample_id","u","v"])
    audited=pd.read_csv(base/"rgbd_sample_audit.csv")
    dimensions=audited.dropna(subset=["rgb_width","rgb_height"])[["rgb_width","rgb_height"]].drop_duplicates()
    if len(dimensions)!=1:
        raise ValueError("Pilot requires one verified RGB resolution")
    # The datasets also verify native dimensions in this pilot before normalizing labels.
    frame=manifest.loc[manifest.modality.eq("product") & manifest.grasp_success.isin([0,1])].merge(
        geom,on="sample_id",validate="one_to_one")
    w,h=dimensions.to_numpy()[0]
    frame=frame.assign(rgb_width=w,rgb_height=h)
    subsets={}
    for split,limit in (("train",1600),("val",450)):
        rows=frame.loc[frame.research_split.eq(split)].sample(frac=1,random_state=42)
        subsets[split]=rows.drop_duplicates("group_id").head(limit)
    pd.concat(subsets.values())[["sample_id", "group_id", "research_split"]].to_parquet(
        out / "rgbd_pilot_cohort.parquet", index=False)
    if set(subsets["train"].group_id)&set(subsets["val"].group_id):
        raise ValueError("Pilot groups overlap")
    start=perf_counter()
    # Small, explicitly bounded resized cache. Depth remains uint16 until model preprocessing.
    buffers={}
    for split,rows in subsets.items():
        dataset=PilotDataset(root,rows,split,size=128)
        loader=DataLoader(dataset,batch_size=32,num_workers=4,prefetch_factor=2,persistent_workers=True)
        batches=list(loader)
        buffers[split]=tuple(torch.cat(parts).cuda() for parts in zip(*batches))
    train_rgb,train_depth,*_=buffers["train"]
    valid=train_depth>0
    unit=torch.quantile(train_depth.float()[valid],.95).clamp_min(1)
    (out/"rgbd_pilot_preprocessing.txt").write_text(f"train_depth_p95_raw={float(unit)}\n")

    def inputs(v):
        rgb,depth,success,uv,dim=v
        d=depth.float()
        # Preserve missingness and raw-code scale without claiming physical depth units.
        depth=torch.stack(((d/unit).clamp(0,3),d.gt(0).float()),1)
        return rgb.permute(0,3,1,2).float()/255,depth,success,uv/dim,dim

    train=inputs(buffers["train"])
    val=inputs(buffers["val"])
    grid=(torch.arange(16,device="cuda")+.5)/16
    gy,gx=torch.meshgrid(grid,grid,indexing="ij")
    coords=torch.stack((gx,gy),-1).reshape(-1,2)
    metrics=[]
    for mode in ("rgb","depth","early","dual"):
        torch.manual_seed(42)
        tick=perf_counter()
        net=SuctionPilot(mode).cuda()
        save=out/f"rgbd_{mode}.pt"
        optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
        amp=torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        if save.exists():
            net.load_state_dict(torch.load(save,weights_only=True)["model"])
        else:
            for epoch in range(epochs):
                net.train()
                for idx in torch.randperm(len(train[0]),device="cuda").split(64):
                    rgb,depth,y,p,dim=[a[idx] for a in train]
                    good=torch.isfinite(p).all(1)&(p>=0).all(1)&(p<=1).all(1)&y.bool()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        logits,map_logits=net(rgb,depth)
                        loss=F.binary_cross_entropy_with_logits(logits,y)
                        if good.any():
                            dist=(coords[None]-p[good,None]).square().sum(2)
                            maps=(-dist/(2*.055**2)).softmax(1)
                            loss-= (maps*map_logits[good].float().log_softmax(1)).sum(1).mean()
                    amp.scale(loss).backward()
                    amp.step(optimizer)
                    amp.update()
            tmp=save.with_suffix(".tmp")
            torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),scaler=amp.state_dict()),tmp)
            tmp.replace(save)
        net.eval()
        with torch.inference_mode():
            pred=[net(a,b) for a,b in zip(val[0].split(64),val[1].split(64))]
            score=torch.cat([x[0] for x in pred]).sigmoid().cpu().numpy()
            point=coords[torch.cat([x[1] for x in pred]).argmax(1)]
        y=val[2].cpu().numpy()
        good=torch.isfinite(val[3]).all(1)&(val[3]>=0).all(1)&(val[3]<=1).all(1)&val[2].bool()
        dist=((point[good]-val[3][good])*val[4][good]).norm(dim=1)
        center=((.5-val[3][good])*val[4][good]).norm(dim=1)
        metrics.append(dict(mode=mode,train=len(train[0]),val=len(y),success_count=int(y.sum()),
                            success_ap=average_precision_score(y,score),success_auc=roc_auc_score(y,score),
                            macro_f1=f1_score(y,score>=.5,average="macro"),
                            balanced_accuracy=balanced_accuracy_score(y,score>=.5),
                            brier=brier_score_loss(y,score),point_samples=len(dist),point_mean_pixels=float(dist.mean()),
                            point_pck50=float((dist<=50).float().mean()),image_center_mean_pixels=float(center.mean()),
                            seconds=perf_counter()-tick,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        print(metrics[-1],flush=True)
        result=pd.DataFrame(metrics)
        result.to_csv(out/"rgbd_pilot.csv",index=False)
        result.to_parquet(out/"rgbd_pilot.parquet",index=False)
    print(f"elapsed_seconds={perf_counter()-start:.1f}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--epochs",type=int,default=5)
    run(**vars(p.parse_args()))
