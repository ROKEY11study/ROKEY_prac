"""Predict annotated suction regions with explicit weak negative supervision."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from aihub_suction_data import GraspPoseDataset
from aihub_suction_yolo import polygons


class Regions(GraspPoseDataset):
    def __getitem__(self,index):
        sample=super().__getitem__(index)
        rgb,depth=sample["rgb"],sample["depth"]
        h,w=rgb.shape[:2]
        size=128
        targets=[]
        for key,field in (("objects","segmentation_points"),("human_annotation_grasp","annotation_points")):
            raster=Image.new("L",(size,size))
            draw=ImageDraw.Draw(raster)
            for annotation in sample["label"].get(key) or ():
                for polygon in polygons(annotation.get(field)):
                    if len(polygon)>=3 and np.isfinite(polygon).all():
                        draw.polygon([tuple(x) for x in polygon*[size/w,size/h]],fill=1)
            targets.append(np.array(raster))
        image=np.array(Image.fromarray(rgb).resize((size,size),Image.Resampling.BILINEAR))
        z=np.array(Image.fromarray(depth).resize((size,size),Image.Resampling.NEAREST),dtype=np.float32)
        return image,z,*targets


class UNetLite(nn.Module):
    def __init__(self,n):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),
                                 nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
        self.full=block(n,24)
        self.mid=block(24,48)
        self.low=block(48,64)
        self.up=block(112,48)
        self.last=nn.Sequential(block(72,24),nn.Conv2d(24,1,1))

    def forward(self,x):
        first=self.full(x)
        second=self.mid(F.max_pool2d(first,2))
        low=self.low(F.max_pool2d(second,2))
        up=self.up(torch.cat([second,F.interpolate(low,scale_factor=2)],1))
        return self.last(torch.cat([first,F.interpolate(up,scale_factor=2)],1))[:,0]


def run(data,out,epochs,verified=False):
    base = out
    source = base / "manifest.parquet"
    blocked = set()
    if verified:
        source = base / "manifest_rgbd_verified.parquet"
        blocked = set(pd.read_parquet(base / "yolo_verified_segment_seed42/staged_instances.parquet",
                                      columns=["group_id"]).group_id)
        out = base / "affordance_verified"
        out.mkdir(exist_ok=True)
    result=[]
    arrays={}
    subsets={}
    details=[]
    for role,n in (("train",720),("val",200)):
        ds=Regions(data,source,role)
        ds.rows=ds.rows.loc[~ds.rows.group_id.isin(blocked)].sample(frac=1,random_state=42).drop_duplicates("group_id").head(n)
        subsets[role] = ds.rows.reset_index(drop=True)
        dl=DataLoader(ds,batch_size=24,num_workers=4,persistent_workers=True)
        arrays[role]=tuple(torch.cat(x).cuda() for x in zip(*dl))
    norm=torch.quantile(arrays["train"][1][arrays["train"][1]>0],.95).clamp_min(1)
    prepar={}
    for role,(rgb,depth,obj,positive) in arrays.items():
        rgb=rgb.permute(0,3,1,2).float()/255
        depth=torch.stack([(depth/norm).clamp(0,3),depth.gt(0).float()],1)
        prepar[role]=(rgb,depth,obj.bool(),positive.bool())
    rgb,depth,obj,positive=prepar["train"]
    known_neg=~obj&~positive
    weak=obj&~positive
    # Unlabeled product pixels can be graspable. Their term receives a weak weight.
    weights=4*positive.float()+.8*known_neg.float()+.15*weak.float()
    base_img,df,oracle,actual=prepar["val"]
    cohort = subsets["val"][["sample_id", "group_id", "product_class", "grasp_success"]]
    if set(subsets["train"].group_id) & set(cohort.group_id):
        raise ValueError("Affordance work groups overlap")
    def score(mask, name, probability=None):
        intersection=(mask&actual).sum().item()
        union=(mask|actual).sum().item()
        count=mask.sum().item()
        truth=actual.sum().item()
        metrics = dict(iou=intersection/max(1,union),dice=2*intersection/max(1,count+truth),
                       precision=intersection/max(1,count),recall=intersection/max(1,truth))
        if verified:
            from sklearn.metrics import average_precision_score
            truth_pixels = actual.flatten().cpu().numpy()
            values = probability if probability is not None else mask
            metrics["pixel_ap"] = average_precision_score(truth_pixels, values.flatten().float().cpu().numpy())
            measurements = cohort.assign(mode=name, intersection=(mask & actual).sum((1, 2)).cpu().numpy(),
                union=(mask | actual).sum((1, 2)).cpu().numpy(), truth=actual.sum((1, 2)).cpu().numpy(),
                predicted=mask.sum((1, 2)).cpu().numpy())
            details.append(measurements)
        return metrics
    result.append(dict(mode="product_mask_oracle",**score(oracle,"product_mask_oracle"),train=len(rgb),val=len(base_img)))
    predicted_mask = None
    if verified:
        from ultralytics import YOLO
        from aihub_suction_mask_fusion import rasterize
        detector = YOLO(base / "yolo_verified_segment_seed42/fit/weights/best.pt")
        raw = GraspPoseDataset(data, subsets["val"], "val")
        masks = []
        for begin in range(0, len(raw), 8):
            observations = [raw[index] for index in range(begin, min(begin+8, len(raw)))]
            predictions = detector.predict([obs["rgb"][:,:,::-1].copy() for obs in observations],
                                          imgsz=512, conf=.25, max_det=20, device=0, verbose=False)
            for obs, prediction in zip(observations, predictions):
                h, w = obs["depth"].shape
                contours = prediction.masks.xy if prediction.masks is not None else ()
                masks.append(rasterize(contours, w, h))
        raw.store.close()
        predicted_mask = torch.as_tensor(np.stack(masks), device="cuda").bool()
        raw_depth = arrays["val"][1][:, None]
        avg = lambda tensor: F.avg_pool2d(tensor, 9, stride=1, padding=4)
        valid_fraction = avg(raw_depth.gt(0).float())
        mean = avg(raw_depth) / valid_fraction.clamp_min(.01)
        variance = avg(raw_depth.square()) / valid_fraction.clamp_min(.01) - mean.square()
        flatness = variance.clamp_min(0).sqrt()[:, 0]
        eligible = predicted_mask & valid_fraction[:, 0].ge(.8)
        result.append(dict(mode="flatness_with_predicted_mask",
                           **score(eligible & flatness.le(3), "flatness_with_predicted_mask",
                                   (-flatness).masked_fill(~eligible, -1e9)), train=0,val=len(base_img)))
    for name in ("rgb","rgbd"):
        torch.manual_seed(42)
        x=rgb if name=="rgb" else torch.cat([rgb,depth],1)
        xx=base_img if name=="rgb" else torch.cat([base_img,df],1)
        net=UNetLite(x.shape[1]).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        amp=torch.amp.GradScaler("cuda")
        checkpoint=out/f"affordance_{name}.pt"
        if checkpoint.exists():
            net.load_state_dict(torch.load(checkpoint,weights_only=True)["model"])
        else:
            for _ in range(epochs):
                net.train()
                for ids in torch.randperm(len(x),device="cuda").split(24):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        z=net(x[ids])
                        loss=F.binary_cross_entropy_with_logits(z,positive[ids].float(),weight=weights[ids])
                    amp.scale(loss).backward()
                    amp.step(opt)
                    amp.update()
            tmp=checkpoint.with_suffix(".tmp")
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),
                            scaler=amp.state_dict(),depth_raw_p95=norm),tmp)
            tmp.replace(checkpoint)
        net.eval()
        with torch.inference_mode(),torch.autocast("cuda",torch.float16):
            logits=torch.cat([net(v) for v in xx.split(24)])
        result.append(dict(mode=name,**score(logits>=0,name,logits),train=len(rgb),val=len(base_img)))
        if predicted_mask is not None:
            mode = f"{name}_with_predicted_mask"
            gated = logits.float().masked_fill(~predicted_mask, -1e9)
            result.append(dict(mode=mode, **score(gated>=0,mode,gated),train=len(rgb),val=len(base_img)))
    if details:
        scores = pd.concat(details, ignore_index=True)
        scores.to_parquet(out / "affordance_group_scores.parquet", index=False)
        cohorts = []
        for axis in ("product_class", "grasp_success"):
            for (mode, label), section in scores.groupby(["mode",axis], dropna=False):
                total = section[["intersection","union","truth","predicted"]].sum()
                cohorts.append(dict(axis=axis, label=label, mode=mode, groups=len(section),
                                    iou=total.intersection/max(1,total.union),
                                    dice=2*total.intersection/max(1,total.truth+total.predicted)))
        pd.DataFrame(cohorts).to_csv(out / "affordance_cohorts.csv", index=False)
    table=pd.DataFrame(result)
    table.to_csv(out/"affordance.csv",index=False)
    table.to_parquet(out/"affordance.parquet",index=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--verified", action="store_true")
    run(**vars(p.parse_args()))
