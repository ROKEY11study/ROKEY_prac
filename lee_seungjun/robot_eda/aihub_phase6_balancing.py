"""Matched cached-feature experiment for GradNorm and PCGrad."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_phase6_baseline import cache_rows, save
from aihub_state_pairs import JOINTS


def run(results,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension"
    frame=pd.read_parquet(source/"full_data/frames.parquet").query("role in ['train','val']").reset_index(drop=True)
    parts=cache_rows(source/"full_embedding",frame.frame_id.to_numpy(str),("rgb","roi"))
    raw=np.c_[parts["rgb"],parts["roi"]].astype(np.float32)
    train=np.flatnonzero(frame.role.eq("train"))
    val=np.flatnonzero(frame.role.eq("val"))
    joint=frame[JOINTS].to_numpy(np.float32)
    pair=pd.read_parquet(source/"pairs/pairs.parquet").query("role in ['train','val']")
    current=pd.Index(frame.frame_id).get_indexer(pair.frame_id_t)
    valid=np.zeros(len(frame),bool)
    valid[current]=True
    delta=np.zeros_like(joint)
    delta[current]=pair[[f"delta_{k}" for k in JOINTS]].to_numpy(np.float32)
    x=torch.from_numpy(StandardScaler().fit(raw[train]).transform(raw)).cuda()
    labels,classes=pd.factorize(frame.behavior,sort=True)
    y=torch.as_tensor(labels,device="cuda")
    qfit=StandardScaler().fit(joint[train])
    dfit=StandardScaler().fit(delta[np.intersect1d(train,current)])
    q=torch.from_numpy(qfit.transform(joint)).cuda()
    d=torch.from_numpy(dfit.transform(delta)).cuda()
    rows=[]
    for seed in (42,43):
        fit=np.random.default_rng(seed).choice(train,48000,replace=False)
        for method in ("fixed","gradnorm","pcgrad"):
            torch.manual_seed(seed)
            enc=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,48),nn.GELU()).cuda()
            heads=nn.ModuleList([nn.Linear(48,len(classes)),nn.Linear(48,6),nn.Linear(48,6)]).cuda()
            weight=nn.Parameter(torch.ones(3,device="cuda"))
            opt=torch.optim.AdamW([*enc.parameters(),*heads.parameters()],lr=.001)
            wopt=torch.optim.Adam([weight],lr=.005)
            checkpoint=output/f"{method}_{seed}.pt"
            if checkpoint.exists():
                state=torch.load(checkpoint,weights_only=True)
                enc.load_state_dict(state["encoder"])
                heads.load_state_dict(state["heads"])
                weight.data.copy_(state["weight"])
            else:
                initial=None
                for epoch in range(8):
                    ids=np.random.default_rng(seed+epoch).permutation(fit)
                    for batch in np.array_split(ids,96):
                        opt.zero_grad(set_to_none=True)
                        z=enc(x[batch])
                        scores,pred,change=[h(z) for h in heads]
                        active=torch.as_tensor(valid[batch],device="cuda")
                        losses=torch.stack([F.cross_entropy(scores,y[batch]),F.smooth_l1_loss(pred,q[batch]),
                                            (F.huber_loss(change,d[batch],reduction="none").mean(1)*active)
                                            .sum()/active.sum().clamp_min(1)])
                        if method=="gradnorm":
                            if initial is None:
                                initial=losses.detach().clamp_min(1e-6)
                            norm=torch.stack([torch.autograd.grad(v,enc[2].weight,retain_graph=True)[0].norm().detach() for v in losses])
                            gradients=norm*weight
                            ratios=losses.detach()/initial
                            target=gradients.detach().mean()*(ratios/ratios.mean()).pow(1.5)
                            wopt.zero_grad(set_to_none=True)
                            (gradients-target).abs().sum().backward()
                            wopt.step()
                            with torch.no_grad():
                                weight.clamp_(.05)
                                weight.mul_(3/weight.sum())
                            (weight.detach()*losses).sum().backward()
                        elif method=="pcgrad":
                            params=tuple(enc.parameters())
                            vectors=[torch.cat([g.flatten() for g in torch.autograd.grad(t,params,retain_graph=True)]) for t in losses]
                            loss=losses.sum()
                            loss.backward()
                            projected=[]
                            for i,v in enumerate(vectors):
                                for j in torch.randperm(len(vectors)).tolist():
                                    if i!=j:
                                        w=vectors[j]
                                        v=v-torch.minimum(v@w,(v@w).new_zeros(()))*w/w.square().sum().clamp_min(1e-12)
                                projected.append(v)
                            combined=torch.stack(projected).sum(0)
                            start=0
                            for param in params:
                                size=param.numel()
                                param.grad.copy_(combined[start:start+size].reshape_as(param))
                                start+=size
                        else:
                            losses.sum().backward()
                        opt.step()
                tmp=checkpoint.with_suffix(".tmp")
                torch.save(dict(encoder=enc.state_dict(),heads=heads.state_dict(),weight=weight.detach(),
                                optimizer=opt.state_dict(),weight_optimizer=wopt.state_dict()),tmp)
                tmp.replace(checkpoint)
            ev=val[valid[val]]
            with torch.inference_mode():
                z=enc(x[val])
                score=heads[0](z).argmax(1).cpu().numpy()
                pred=qfit.inverse_transform(heads[1](z).cpu().numpy())
                change=dfit.inverse_transform(heads[2](enc(x[ev])).cpu().numpy())
            rows.append(dict(seed=seed,mode=method,macro_f1=f1_score(labels[val],score,average="macro"),
                             pose_mae=np.abs(joint[val]-pred).mean(),delta_rmse=np.sqrt(np.square(delta[ev]-change).mean()),
                             w_action=float(weight[0].detach()),w_joints=float(weight[1].detach()),
                             w_delta=float(weight[2].detach())))
            print(rows[-1],flush=True)
            save(rows,output,"balancing")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
