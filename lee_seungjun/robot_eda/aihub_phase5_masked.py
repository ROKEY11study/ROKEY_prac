"""RoboPEPP-inspired ROI patch regression with a frozen feature teacher."""
import argparse
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from aihub_cnn_finetune import Transfer, spatial
from aihub_state_pairs import JOINTS


def run(source, followup, weights, output):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source/"full_data/frames.parquet")
    pixels = followup/"cnn_full/pixels"
    images = np.load(pixels/"pixels.npy",mmap_mode="r")
    if not np.array_equal(np.load(pixels/"ids.npy"),frame.frame_id.to_numpy(str)):
        raise ValueError("Pixel order mismatch")
    _, boxes, found = spatial(source/"full_embedding",frame)
    pose = followup/"cnn_full/pose"
    scaler = joblib.load(pose/"joint_scaler.joblib")
    raw = frame[JOINTS].to_numpy(np.float32)
    q = scaler.transform(raw)
    fit = np.flatnonzero(frame.role.eq("train"))
    valid = np.flatnonzero(frame.role.eq("val"))
    rng=np.random.default_rng(42)
    train = rng.choice(fit,8192,replace=False)
    val = rng.choice(valid,3000,replace=False)
    rows=[]
    retrieval=[]
    rg=np.random.default_rng(42)
    gallery=rg.choice(fit,16000,replace=False)
    query=rg.choice(valid,4000,replace=False)
    standardized=StandardScaler().fit(raw[fit]).transform(raw)
    tree=NearestNeighbors(n_neighbors=20).fit(standardized[gallery])
    oracle=tree.kneighbors(standardized[query],return_distance=False)

    def batch(idx):
        rgb=torch.from_numpy(images[idx].copy()).cuda().permute(0,3,1,2).float()/255
        box=torch.from_numpy(boxes[idx]).cuda()
        coords=torch.cat([torch.arange(len(idx),device="cuda")[:,None].float(),box],dim=1)
        crop=roi_align(rgb,coords,(160,160),sampling_ratio=1,aligned=True)
        return torch.where(torch.from_numpy(found[idx]).cuda()[:,None,None,None],crop,rgb)

    def features(model, view):
        normalization=((view-model.mean)/model.std).contiguous(memory_format=torch.channels_last)
        x=model.net
        return x.layer4(x.layer3(x.layer2(x.layer1(x.maxpool(x.relu(x.bn1(x.conv1(normalization))))))))

    def occlude(view):
        mask=(torch.rand((len(view),1,5,5),device="cuda")<.35)
        return torch.where(F.interpolate(mask.float(),(160,160),mode="nearest").bool(),.45,view),mask

    for seed in (42,43):
        base = pose/f"resnet18_partial_roi_{seed}/best.pt"
        teacher=Transfer("resnet18","partial","roi","pose",6,weights).cuda().eval().requires_grad_(False)
        teacher.load_state_dict(torch.load(base,weights_only=True))
        with torch.inference_mode(), torch.autocast("cuda",torch.float16):
            p=np.concatenate([teacher.head(features(teacher,batch(idx)).mean(dim=(2,3))).float().cpu().numpy()
                              for idx in np.array_split(query,50)])
        nearest=tree.kneighbors(p,return_distance=False)
        angles=standardized[query]
        metrics={f"recall{k}":(oracle[:,:k,None]==nearest[:,None,:k]).any(axis=2).mean() for k in (1,5,10,20)}
        retrieval.append(dict(mode="roi_finetuned",seed=seed,role="val",**metrics,
                              pose_distance10=np.linalg.norm(standardized[gallery[nearest[:,:10]]]-angles[:,None],axis=-1).mean()))
        for mode in ("reference","clean_control","patch_only","masked_prediction"):
            start=monotonic()
            torch.manual_seed(seed)
            net=Transfer("resnet18","partial","roi","pose",6,weights).cuda()
            net.load_state_dict(teacher.state_dict())
            predictor=nn.Conv2d(512,512,1).cuda()
            opt=torch.optim.AdamW([*filter(lambda p:p.requires_grad,net.parameters()),*predictor.parameters()],lr=2e-5)
            amp=torch.amp.GradScaler("cuda")
            path=output/f"{mode}_{seed}.pt"
            if path.exists():
                net.load_state_dict(torch.load(path,weights_only=True)["model"])
            elif mode!="reference":
                net.train()
                for idx in np.array_split(train,128):
                    rgb=batch(idx)
                    masked,mask=occlude(rgb)
                    view=rgb if mode=="clean_control" else masked
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        z=features(net,view)
                        p=net.head(z.mean(dim=(2,3)))
                        loss=F.smooth_l1_loss(p,torch.from_numpy(q[idx]).cuda(),beta=.5)
                        if mode=="masked_prediction":
                            with torch.no_grad():
                                target=features(teacher,rgb)
                            error=(F.normalize(predictor(z).float(),dim=1)-F.normalize(target.float(),dim=1)).square().sum(1)
                            weight=mask[:,0].float()
                            loss=loss+.25*(error*weight).sum()/weight.sum().clamp_min(1)
                    amp.scale(loss).backward()
                    amp.step(opt)
                    amp.update()
                pending=path.with_suffix(".tmp")
                torch.save(dict(model=net.state_dict(),predictor=predictor.state_dict(),
                                optimizer=opt.state_dict(),scaler=amp.state_dict()),pending)
                pending.replace(path)
            net.eval()
            elapsed=monotonic()-start
            with torch.inference_mode(),torch.autocast("cuda",torch.float16):
                for probe in ("clean","occlusion","resolution"):
                    pp=[]
                    for idx in np.array_split(val,40):
                        view=batch(idx)
                        if probe=="occlusion":
                            view[:,:,54:106,54:106]=.45
                        if probe=="resolution":
                            view=F.interpolate(F.interpolate(view,(40,40),mode="area"),(160,160),
                                               mode="bilinear",align_corners=False)
                        pp.append(net.head(features(net,view).mean(dim=(2,3))).float().cpu().numpy())
                    p=scaler.inverse_transform(np.concatenate(pp))
                    error=np.abs(p-raw[val])
                    rows.append(dict(mode=mode,seed=seed,probe=probe,role="val",rows=len(val),
                                     mae=error.mean(),rmse=np.sqrt(np.square(error).mean()),
                                     r2=r2_score(raw[val],p),j6=error[:,-1].mean(),
                                     j6_p95=np.quantile(error[:,-1],.95),j6_p99=np.quantile(error[:,-1],.99),
                                     seconds=elapsed))
            print(mode,seed,flush=True)
    pd.DataFrame(retrieval).to_csv(output/"roi_retrieval.csv",index=False)
    result=pd.DataFrame(rows)
    result.to_csv(output/"results.csv",index=False)
    result.to_parquet(output/"results.parquet",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("source","followup","weights","output"):
        p.add_argument(field,type=Path)
    run(**vars(p.parse_args()))
