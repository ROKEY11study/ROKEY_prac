"""Locked CNN sensitivity tests and background-only behavior controls."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, r2_score
import torch
from torch.nn import functional as F

from aihub_cnn_finetune import PIXELS, Transfer, spatial, encoder
from aihub_state_pairs import JOINTS


@torch.inference_mode()
def run(args):
    p=args.full
    frame=pd.read_parquet(args.source/"full_data/frames.parquet")
    images=np.load(p/"pixels/pixels.npy",mmap_mode="r")
    if not np.array_equal(np.load(p/"pixels/ids.npy"),frame.frame_id.to_numpy(str)):
        raise ValueError("Pixel cache mismatch")
    bits,boxes,found=spatial(args.source/"full_embedding",frame)
    args.output.mkdir(parents=True,exist_ok=True)
    rand=np.random.default_rng(73)
    val=frame.index[frame.role.eq("val")].to_numpy()
    test=frame.index[frame.role.eq("test")].to_numpy()
    choices={role:np.sort(rand.choice(ids,min(len(ids),3000),replace=False))
             for role,ids in (("val",val),("historical_test",test))}
    envelope=np.bitwise_or.reduce(bits[frame.role.eq("train").to_numpy()],axis=0)
    fixed_mask=torch.from_numpy(np.unpackbits(envelope).reshape(1,1,80,80)).cuda().float()
    fixed_mask=F.interpolate(F.max_pool2d(fixed_mask,5,stride=1,padding=2),
                             size=(PIXELS,PIXELS),mode="nearest").bool()
    output=[]

    def batch(idx):
        rgb=torch.from_numpy(images[idx].copy()).permute(0,3,1,2).cuda()
        mask=torch.from_numpy(np.unpackbits(bits[idx],axis=1).reshape(-1,1,80,80)).cuda()
        return rgb,mask

    for task in ("action","pose"):
        lock=json.loads((p/task/"lock.json").read_text())
        scale=joblib.load(p/task/"joint_scaler.joblib")
        q=scale.transform(frame[JOINTS].to_numpy(np.float32))
        classes=lock["classes"]
        seed=min(lock["seeds"])
        options=[(lock["backbone"],lock["freeze"],lock["view"])]
        baseline=("resnet18","frozen","rgb" if task=="action" else "rgb_mask")
        if baseline!=options[0]: options.append(baseline)
        for name,freeze,view in options:
            net=Transfer(name,freeze,view,task,len(classes) if task=="action" else 6,args.weights).cuda().eval()
            net.load_state_dict(torch.load(p/task/f"{name}_{freeze}_{view}_{seed}/best.pt",weights_only=True))
            for role,choice in choices.items():
                for mode in ("clean","darker","brighter","central_occlusion","reduced_resolution",
                             "replacement_background","remove_robot_pixels","background_only_zero_joint_mask"):
                    pred=[]
                    for i in range(0,len(choice),80):
                        idx=choice[i:i+80]
                        rgb,mask=batch(idx)
                        mask_pixels=F.interpolate(mask.float(),size=(PIXELS,PIXELS),mode="nearest").bool()
                        joint=torch.from_numpy(q[idx]).cuda()
                        detection=torch.from_numpy(found[idx]).cuda()
                        if mode in ("darker","brighter"):
                            rgb=(rgb.float()*(.55 if mode=="darker" else 1.30)).clamp(0,255).to(torch.uint8)
                        elif mode=="central_occlusion":
                            rgb[:,:,PIXELS//3:2*PIXELS//3,PIXELS//3:2*PIXELS//3]=114
                            mask[:,:,27:53,27:53]=0
                        elif mode=="reduced_resolution":
                            rgb=F.interpolate(F.interpolate(rgb.float(),size=(40,40),mode="area"),
                              size=(PIXELS,PIXELS),mode="bilinear",align_corners=False).to(torch.uint8)
                            mask=F.interpolate(F.interpolate(mask.float(),size=(20,20),mode="area"),
                                               size=(80,80),mode="nearest").ge(.5).to(torch.uint8)
                        elif mode=="replacement_background":
                            donor_idx=np.roll(choice,17)[i:i+len(idx)]
                            donor,donor_mask=batch(donor_idx)
                            donor_shape=F.interpolate(donor_mask.float(),size=(PIXELS,PIXELS),mode="nearest").bool()
                            rgb=torch.where(mask_pixels,rgb,torch.where(donor_shape,114,donor))
                        elif mode=="remove_robot_pixels":
                            rgb=torch.where(mask_pixels,114,rgb)
                        elif mode=="background_only_zero_joint_mask":
                            rgb=torch.where(fixed_mask,114,rgb)
                            mask.zero_()
                            joint.zero_()
                            detection.zero_()
                        with torch.autocast("cuda",torch.float16):
                            z=net(rgb,mask,torch.from_numpy(boxes[idx]).cuda(),
                                  detection,joint)
                        pred.append(z.float().cpu().numpy())
                    pred=np.concatenate(pred)
                    scores={"macro_f1":f1_score(frame.behavior.iloc[choice],np.array(classes)[pred.argmax(1)],
                                                 average="macro")} if task=="action" else {
                        "mae":np.abs(frame[JOINTS].iloc[choice].to_numpy()-scale.inverse_transform(pred)).mean()}
                    output.append(dict(task=task,candidate=f"{name}_{freeze}_{view}",role=role,
                                       perturbation=mode,rows=len(choice),seed=seed,**scores))
    pd.DataFrame(output).to_csv(args.output/"image_shifts.csv",index=False)

    backbone,_,_=encoder("resnet18","frozen",args.weights)
    backbone=backbone.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    training=np.sort(rand.choice(frame.index[frame.role.eq("train")],12000,replace=False))
    val=np.sort(rand.choice(val,3000,replace=False))
    samples={}
    for role,idx in (("train",training),("val",val)):
        features=[[],[]]
        for i in range(0,len(idx),96):
            rgb,mask=batch(idx[i:i+96])
            versions=(rgb,torch.where(fixed_mask,114,rgb))
            for j,x in enumerate(versions):
                with torch.autocast("cuda",torch.float16):
                    z=backbone((x.float()/255-mean)/std)
                features[j].append(z.float().cpu().numpy())
        samples[role]=[np.concatenate(c) for c in features]
    results=[]
    for j,kind in enumerate(("whole_rgb","background_only")):
        head=SGDClassifier(loss="log_loss",max_iter=20,tol=None,random_state=42)
        head.fit(samples["train"][j],frame.behavior.iloc[training])
        results.append(dict(input=kind,train=len(training),val=len(val),
            macro_f1=f1_score(frame.behavior.iloc[val],head.predict(samples["val"][j]),average="macro")))
    pd.DataFrame(results).assign(
        removed_fraction=float(fixed_mask.float().mean())
    ).to_csv(args.output/"background_control.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("source","full","weights","output"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    run(args)
