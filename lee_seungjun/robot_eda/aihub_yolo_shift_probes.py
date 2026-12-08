"""Measure fixed detector/segmenter sensitivity to controlled image perturbations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn.functional import interpolate
from ultralytics import YOLO, settings


@torch.inference_mode()
def run(args):
    settings.update({"sync":False})
    args.output.mkdir(parents=True,exist_ok=True)
    frame=pd.read_parquet(args.source/"full_data/frames.parquet")
    cache=args.source/"full_embedding"
    detector=YOLO(str(args.detector))
    segmenter=YOLO(str(args.source/"full_seg/fit/weights/best.pt"))
    rng=np.random.default_rng(42)
    rows=[]
    for role in ("val","test"):
        part=frame[frame.role.eq(role)].sample(n=256,random_state=42).reset_index(drop=True)
        Oracle={}
        keys=set(part.frame_id)
        for path in sorted(cache.glob("*.npz")):
            with np.load(path) as data:
                shard_ids=data["frame_id"]
                matches=[i for i,key in enumerate(shard_ids) if key in keys]
                if matches:
                    for i,mask in zip(matches,data["mask_bits"][matches,1]):
                        Oracle[shard_ids[i]]=np.unpackbits(mask).reshape(80,80)
        pixels=[];coords=[]
        for item in part.itertuples():
            with Image.open(args.root/item.image_path) as im:
                pixels.append(np.asarray(im.convert("RGB").resize((640,360),Image.Resampling.BILINEAR)))
            points=np.fromstring((args.source/"full_data/labels"/role/f"{item.frame_id}.txt").read_text(),
                                 sep=" ")[1:].reshape(-1,2)
            coords.append(np.r_[points.min(0),points.max(0)]*[640,360,640,360]+[0,140,0,140])
        raw=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2)
        truth=torch.from_numpy(np.stack([Oracle[i] for i in part.frame_id]))
        box=torch.tensor(np.array(coords),device="cuda",dtype=torch.float32)
        for mode in ("clean","darker","brighter","occlusion","reduced_resolution","background_swap",
                     "robot_removed"):
            values=[]
            for start in range(0,len(part),16):
                x=raw[start:start+16].cuda().float()/255
                mask=truth[start:start+len(x)].cuda().unsqueeze(1).float()
                shape=interpolate(mask,size=(360,640),mode="nearest").bool()
                if mode in ("darker","brighter"):
                    x=(x*(.55 if mode=="darker" else 1.30)).clamp(0,1)
                if mode=="occlusion":
                    x[:,:,125:230,245:395]=.45
                if mode=="reduced_resolution":
                    x=interpolate(interpolate(x,size=(90,160),mode="area"),size=(360,640),
                                  mode="bilinear",align_corners=False)
                if mode=="background_swap":
                    donor=(np.arange(start,start+len(x))+17)%len(part)
                    donor_rgb=raw[donor].cuda().float()/255
                    donor_mask=interpolate(truth[donor].cuda().unsqueeze(1).float(),
                                           size=(360,640),mode="nearest").bool()
                    x=torch.where(shape,x,torch.where(donor_mask,.45,donor_rgb))
                if mode=="robot_removed":
                    x=torch.where(shape,.45,x)
                canvas=torch.nn.functional.pad(x,(0,0,140,140),value=114./255)
                det=detector.predict(canvas,conf=.25,classes=[0],max_det=1,device=0,quantize=16,verbose=False)
                seg=segmenter.predict(canvas,conf=.25,classes=[0],max_det=1,device=0,quantize=16,verbose=False)
                for j,(d,s,t,b) in enumerate(zip(det,seg,mask,box[start:start+len(x)])):
                    iou=0.
                    if len(d.boxes):
                        pred=d.boxes.xyxy[0]
                        overlap=(torch.minimum(pred[2:],b[2:])-torch.maximum(pred[:2],b[:2])).clamp_min(0).prod()
                        iou=float(overlap/((pred[2:]-pred[:2]).prod()+(b[2:]-b[:2]).prod()-overlap).clamp_min(1))
                    miou=0.
                    if s.masks is not None:
                        small=interpolate(s.masks.data[None,:1,140:500].float(),size=(80,80),
                                          mode="nearest")[0].bool()
                        gt=t.bool()
                        miou=float((small&gt).sum()/(small|gt).sum().clamp_min(1))
                    values.append((iou,miou,bool(len(d.boxes)),s.masks is not None))
            v=np.array(values)
            rows.append(dict(role=role,mode=mode,rows=len(v),box_mean_iou=v[:,0].mean(),
                             mask_mean_iou=v[:,1].mean(),box_iou50=(v[:,0]>=.5).mean(),
                             mask_iou50=(v[:,1]>=.5).mean(),detection_rate=v[:,2].mean(),
                             mask_detection_rate=v[:,3].mean()))
    pd.DataFrame(rows).to_csv(args.output/"yolo_shifts.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("root","source","detector","output"):
        cli.add_argument(field,type=Path)
    run(cli.parse_args())
