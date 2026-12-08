"""Cached-feature Gradient Blending adaptation with internal group calibration."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from aihub_loss_ablation import inputs


class Fusion(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoders=nn.ModuleList(nn.Sequential(nn.Linear(w,48),nn.GELU()) for w in (6,512,512))
        self.heads=nn.ModuleList(nn.Linear(48,classes) for _ in range(3))
        self.fusion=nn.Sequential(nn.Linear(144,128),nn.GELU(),nn.Linear(128,classes))

    def forward(self, x, keep):
        z=[enc(t) for enc,t in zip(self.encoders,x)]
        return [head(t) for head,t in zip(self.heads,z)]+[self.fusion(torch.cat([t*keep[i] for i,t in enumerate(z)],1))]


def run(source, output):
    output.mkdir(parents=True,exist_ok=True)
    frame, raw, q, _, _ = inputs(source,"pose")
    train=np.flatnonzero(frame.role.eq("train"))
    val=np.flatnonzero(frame.role.eq("val"))
    x=[torch.as_tensor(StandardScaler().fit(t[train]).transform(t),device="cuda") for t in (q,raw[:,:512],raw[:,512:])]
    y=torch.as_tensor(pd.Categorical(frame.behavior).codes.astype(np.int64),device="cuda")
    rows=[]
    calibration=[]
    for seed in (42,43):
        take=np.random.default_rng(seed).choice(train,32000,replace=False)
        i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(
            take,groups=frame.video_id.iloc[take]))
        fit, inner=take[i],take[j]
        mix=torch.ones(4,device="cuda")/4
        available=torch.ones(3,device="cuda")

        def losses(net, ids, keep):
            return torch.stack([F.cross_entropy(p,y[ids]) for p in net([t[ids] for t in x],keep)])

        def fit_model(net, optimizer, ids, epochs, w, drop):
            net.train()
            scaler=torch.amp.GradScaler("cuda")
            for e in range(epochs):
                batches=np.array_split(np.random.default_rng(seed+e).permutation(ids),max(1,len(ids)//256))
                for idx in batches:
                    keep=available
                    if drop and torch.rand((),device="cuda")<.35:
                        keep=available.clone()
                        keep[torch.randint(3,(),device="cuda")]=0
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        ls=losses(net,idx,keep)
                        loss=ls@w
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            return scaler.state_dict()

        torch.manual_seed(seed)
        probe=Fusion(int(y.max())+1).cuda()
        with torch.no_grad():
            fit_before=losses(probe,fit,available)
            cal_before=losses(probe,inner,available)
        fit_model(probe,torch.optim.AdamW(probe.parameters(),lr=.001),fit,2,mix,False)
        with torch.no_grad():
            gain=cal_before-losses(probe,inner,available)
            overfit=fit_before-losses(probe,fit,available)-gain
            heuristic=gain.clamp_min(0)/overfit.square().clamp_min(.0025)
            weights=heuristic/heuristic.sum() if heuristic.sum()>0 else mix
        calibration.append(dict(seed=seed,**{f"w{i}":float(a) for i,a in enumerate(weights)}))
        for mode in ("fusion_only","equal","blend","dropout","blend_dropout"):
            start=monotonic()
            torch.manual_seed(seed)
            net=Fusion(int(y.max())+1).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            w=weights if mode.startswith("blend") else mix
            if mode=="fusion_only":
                w=torch.tensor([0.,0.,0.,1.],device="cuda")
            path=output/f"{mode}_{seed}.pt"
            if path.exists():
                state=torch.load(path,weights_only=True)
                net.load_state_dict(state["model"])
            else:
                amp=fit_model(net,opt,take,5,w,mode.endswith("dropout"))
                state=dict(model=net.state_dict(),optimizer=opt.state_dict(),scaler=amp,weights=w,
                           seconds=monotonic()-start)
                tmp=path.with_suffix(".tmp")
                torch.save(state,tmp)
                tmp.replace(path)
            net.eval()
            with torch.inference_mode():
                for missing in (-1,0,1,2):
                    keep=available.clone()
                    if missing>=0:
                        keep[missing]=0
                    logits=net([t[val] for t in x],keep)[-1]
                    score=f1_score(y[val].cpu().numpy(),logits.argmax(1).cpu().numpy(),average="macro")
                    rows.append(dict(mode=mode,seed=seed,role="val",omitted=missing,macro_f1=score,
                                     seconds=state["seconds"]))
    pd.DataFrame(calibration).to_csv(output/"weights.csv",index=False)
    result=pd.DataFrame(rows)
    result.to_csv(output/"results.csv",index=False)
    result.to_parquet(output/"results.parquet",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
