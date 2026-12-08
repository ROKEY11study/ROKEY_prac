"""Matched fine-grained regression heads with optional shared action supervision."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_loss_ablation import inputs
from aihub_state_pairs import JOINTS


class Heads(nn.Module):
    def __init__(self,n,classes,independent):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n,256),nn.GELU(),nn.Linear(256,128),nn.GELU())
        self.independent=independent
        self.q=(nn.ModuleList(nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,1))
                             for _ in range(6)) if independent else nn.Linear(128,6))
        self.behavior=nn.Linear(128,classes)

    def forward(self,x):
        z=self.encoder(x)
        coordinates=torch.cat([head(z) for head in self.q],1) if self.independent else self.q(z)
        return coordinates,self.behavior(z)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    frame,raw,target,_,_=inputs(args.source,"pose")
    masks={r:frame.role.eq(r).to_numpy() for r in ("train","val","test")}
    xfit=StandardScaler().fit(raw[masks["train"]])
    yfit=StandardScaler().fit(target[masks["train"]])
    joblib.dump(dict(input=xfit,target=yfit),args.output/"scalers.joblib")
    x={r:torch.from_numpy(xfit.transform(raw[m])).cuda() for r,m in masks.items()}
    y={r:torch.from_numpy(yfit.transform(target[m])).cuda() for r,m in masks.items()}
    classes=pd.Categorical(frame.behavior).codes.astype(np.int64)
    labels=torch.as_tensor(classes[masks["train"]],device="cuda")
    weight=torch.as_tensor(yfit.scale_/yfit.scale_.mean(),device="cuda",dtype=torch.float32)
    configurations=(("shared",False,False,False),("independent",True,False,False),
                    ("multitask",False,True,False),("raw_mae_weighting",False,False,True))
    rows=[]
    for name,independent,multi,weighted in configurations:
        for seed in (42,43):
            torch.manual_seed(seed)
            net=Heads(raw.shape[1],len(np.unique(classes)),independent).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            amp=torch.amp.GradScaler("cuda")
            best=float("inf")
            logs=[]
            out=args.output/f"{name}_{seed}"
            out.mkdir(exist_ok=True)
            for epoch in range(args.epochs):
                net.train()
                for ix in torch.randperm(len(labels),device="cuda").split(512):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        pose,behavior=net(x["train"][ix])
                        error=(pose-y["train"][ix]).abs()
                        loss=(error*weight if weighted else error).mean()
                        if multi:
                            loss+=.2*F.cross_entropy(behavior,labels[ix])
                    amp.scale(loss).backward()
                    amp.step(opt)
                    amp.update()
                net.eval()
                with torch.inference_mode():
                    val=yfit.inverse_transform(net(x["val"])[0].cpu().numpy())
                error=np.abs(val-target[masks["val"]]).mean()
                logs.append((epoch+1,float(loss.detach()),float(error)))
                if error<best:
                    best=error
                    torch.save(net.state_dict(),out/"best.pt")
            pd.DataFrame(logs,columns=["epoch","last_batch_loss","validation_mae"]).to_csv(
                out/"curves.csv",index=False)
            net.load_state_dict(torch.load(out/"best.pt",weights_only=True))
            for r in ("val","test"):
                with torch.inference_mode():
                    pred=yfit.inverse_transform(net(x[r])[0].cpu().numpy())
                actual=target[masks[r]]
                e=np.abs(pred-actual)
                for pos,j in enumerate(JOINTS):
                    rows.append(dict(mode=name,seed=seed,role=r,joint=j,mae=e[:,pos].mean(),
                        rmse=np.square(e[:,pos]).mean()**.5,r2=r2_score(actual[:,pos],pred[:,pos])))
            print(name,seed,round(float(best),5),flush=True)
            pd.DataFrame(rows).to_csv(args.output/"joint_metrics.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--epochs",type=int,default=12)
    run(cli.parse_args())
