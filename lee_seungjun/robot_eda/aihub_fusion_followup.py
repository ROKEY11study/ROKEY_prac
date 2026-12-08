"""Controlled fusion and class imbalance comparisons using stored visual features."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_state_comparison import report_probabilities
from aihub_state_pairs import FAILURE, JOINTS
from aihub_vision_behavior import paired_interval


def load_rgb(root, frame):
    pieces, ids = [], []
    for path in sorted((root / "full_embedding").glob("*.npz")):
        with np.load(path) as z:
            pieces.append(z["rgb"])
            ids.append(z["frame_id"])
    if not np.array_equal(np.concatenate(ids),frame.frame_id.to_numpy(str)):
        raise ValueError("Feature order mismatch")
    return np.concatenate(pieces).astype(np.float32)


class Fusion(nn.Module):
    def __init__(self, modes, strategy, classes):
        super().__init__()
        self.strategy=strategy
        self.joint=nn.Sequential(nn.Linear(modes[0],64),nn.GELU())
        self.visual=nn.Sequential(nn.Linear(modes[1],64),nn.GELU())
        self.joint_logits=nn.Linear(64,classes)
        self.vision_logits=nn.Linear(64,classes)
        self.early=nn.Sequential(nn.Linear(sum(modes),256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),
                                 nn.Linear(256,256),nn.ReLU(),nn.Linear(256,classes))
        self.inter=nn.Sequential(nn.Linear(128 if strategy=="intermediate" else 64,128),nn.GELU(),
                                 nn.Linear(128,classes))
        self.gate=nn.Linear(128,64)
        self.attention=nn.MultiheadAttention(64,4,batch_first=True)
        self.alpha=nn.Parameter(torch.zeros(()))
        self.active={"early":("early",),"late":("joint","visual","joint_logits","vision_logits","alpha"),
                     "intermediate":("joint","visual","inter"),"gated":("joint","visual","gate","inter"),
                     "attention":("joint","visual","attention","inter")}[strategy]
        for name,param in self.named_parameters():
            param.requires_grad_(name.split(".")[0] in self.active)

    def forward(self,q,z):
        if self.strategy=="early":
            return self.early(torch.cat([q,z],1))
        a,b=self.joint(q),self.visual(z)
        if self.strategy=="late":
            alpha=self.alpha.sigmoid()
            return alpha*self.joint_logits(a)+(1.-alpha)*self.vision_logits(b)
        pair=torch.cat([a,b],1)
        if self.strategy=="intermediate":
            return self.inter(pair)
        if self.strategy=="gated":
            gate=self.gate(pair).sigmoid()
            return self.inter(gate*a+(1.-gate)*b)
        s=torch.stack([a,b],dim=1)
        return self.inter(self.attention(s,s,s,need_weights=False)[0].mean(1))


def loss_fn(output,y,policy,counts,failure_ids):
    loss=F.cross_entropy(output.float(),y,reduction="none")
    if policy=="focal":
        return ((1.-torch.exp(-loss))**2*loss).mean()
    if policy in ("linear_weight","sqrt_weight","effective_num"):
        if policy=="effective_num":
            weights=(1-.9999)/(1-.9999**counts.float())
        else:
            weights=counts.float().reciprocal().pow(.5 if policy=="sqrt_weight" else 1.)
        return (loss*weights[y]).sum()/weights[y].sum()
    if policy=="hard_mining":
        return loss.topk(max(1,int(.7*len(loss)))).values.mean()
    if policy=="hierarchical":
        flag=(y[:,None]==failure_ids).any(1).float()
        normal=torch.ones(output.shape[1],device=output.device,dtype=torch.bool)
        normal[failure_ids]=False
        logits=output[:,failure_ids].float().logsumexp(1)-output[:,normal].float().logsumexp(1)
        return loss.mean()+.2*F.binary_cross_entropy_with_logits(logits,flag)
    return loss.mean()


def scores(net,q,z):
    net.eval()
    with torch.inference_mode(),torch.autocast("cuda",torch.float16):
        return np.concatenate([net(a,b).float().softmax(1).cpu().numpy()
                               for a,b in zip(q.split(1024),z.split(1024))])


def thresholds(y,p,max_fpr=.01,min_precision=.35):
    precision,recall,t=precision_recall_curve(y,p)
    negatives=np.sort(p[~y])[::-1]
    limit=np.nextafter(negatives[int(np.floor(max_fpr*len(negatives)))],np.inf)
    viable=np.flatnonzero((t>=limit)&(precision[:-1]>=min_precision))
    return float(t[viable[np.argmax(recall[viable])]]) if len(viable) else float(np.nextafter(p.max(),np.inf))


def operating(y,p,t):
    positive=p>=t
    tp=(y&positive).sum()
    return dict(positives=int(y.sum()),true_positive=int(tp),precision=float(tp/max(positive.sum(),1)),
                recall=float(tp/max(y.sum(),1)),fpr=float((~y&positive).sum()/max((~y).sum(),1)),
                ap=float(average_precision_score(y,p)),
                f1=float(2*tp/max(y.sum()+positive.sum(),1)))


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    args.output.mkdir(parents=True,exist_ok=True)
    frame=pd.read_parquet(args.source/"full_data/frames.parquet")
    groups={r:frame.role.eq(r).to_numpy() for r in ("train","val","test")}
    classes=sorted(frame.loc[groups["train"],"behavior"].unique())
    y=np.array([classes.index(c) for c in frame.behavior])
    failure=[classes.index(c) for c in FAILURE]
    fail_gpu=torch.tensor(failure,device="cuda")
    transforms=[]
    for raw in (frame[JOINTS].to_numpy(np.float32),load_rgb(args.source,frame)):
        scale=StandardScaler().fit(raw[groups["train"]])
        transforms.append({r:torch.from_numpy(scale.transform(raw[mask])).cuda() for r,mask in groups.items()})
    q,z=transforms
    target=torch.tensor(y[groups["train"]],device="cuda")
    counts=torch.bincount(target)
    dimensions=(q["train"].shape[1],z["train"].shape[1])
    validation,locked={},{}
    policies=["linear_weight","sqrt_weight","focal","effective_num","weighted_sampler","oversample",
              "hard_mining","hierarchical"]

    def fit(strategy,policy,seed):
        key=f"{strategy}_{policy}_{seed}"
        dest=args.output/key
        dest.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        net=Fusion(dimensions,strategy,len(classes)).cuda()
        optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001,weight_decay=.001)
        amp=torch.amp.GradScaler("cuda")
        trace,best=[], -1.
        start=monotonic()
        gpu=torch.cuda
        gpu.reset_peak_memory_stats()
        for epoch in range(args.epochs):
            net.train()
            if policy=="weighted_sampler":
                order=torch.multinomial(counts.float().reciprocal()[target],len(target),replacement=True)
            elif policy=="oversample":
                parts=[]
                for label in range(len(classes)):
                    ix=torch.nonzero(target==label).flatten()
                    parts.append(ix[torch.randint(len(ix),(len(target)//len(classes),),device="cuda")])
                order=torch.cat(parts)
                order=order[torch.randperm(len(order),device="cuda")]
            else:
                order=torch.randperm(len(target),device="cuda")
            for idx in order.split(512):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",torch.float16):
                    logits=net(q["train"][idx],z["train"][idx])
                    loss=loss_fn(logits,target[idx],policy,counts,fail_gpu)
                amp.scale(loss).backward()
                amp.step(optimizer)
                amp.update()
            p=scores(net,q["val"],z["val"])
            f1=f1_score(y[groups["val"]],p.argmax(1),average="macro")
            trace.append((epoch+1,float(loss),f1))
            if f1>best:
                best=f1
                torch.save(net.state_dict(),dest/"best.pt")
                validation[key]=p
        pd.DataFrame(trace,columns=["epoch","last_batch_loss","val_macro_f1"]).to_csv(dest/"curve.csv",index=False)
        locked[key]=dict(strategy=strategy,policy=policy,seed=seed,validation=best,seconds=monotonic()-start,
                         parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
                         cuda_mib=gpu.max_memory_reserved()/2**20)
        print(key,round(best,4),flush=True)

    for strategy in ("early","late","intermediate","gated","attention"):
        for seed in args.seeds:
            fit(strategy,"ce",seed)
    comparison=pd.DataFrame(locked.values()).groupby("strategy").validation.mean()
    chosen=comparison.idxmax()
    for policy in policies:
        for seed in args.seeds:
            fit(chosen,policy,seed)
    # Dedicated binary heads. Shared clean fusion representation remains frozen.
    binary={}
    for label in failure:
        for seed in args.seeds:
            key=f"binary_{label}_{seed}"
            torch.manual_seed(seed)
            head=nn.Sequential(nn.Linear(sum(dimensions),128),nn.GELU(),nn.Linear(128,1)).cuda()
            optimizer=torch.optim.AdamW(head.parameters(),lr=.001)
            truth=target.eq(label).float()
            weight=(len(truth)-truth.sum())/truth.sum()
            inputs={r:torch.cat([q[r],z[r]],1) for r in groups}
            for epoch in range(args.epochs):
                for idx in torch.randperm(len(truth),device="cuda").split(512):
                    optimizer.zero_grad(set_to_none=True)
                    loss=F.binary_cross_entropy_with_logits(head(inputs["train"][idx]).flatten(),truth[idx],
                                                            pos_weight=weight)
                    loss.backward()
                    optimizer.step()
            with torch.inference_mode():
                p=head(inputs["val"]).sigmoid().flatten().cpu().numpy()
            dest=args.output/key
            dest.mkdir(exist_ok=True)
            torch.save(head.state_dict(),dest/"best.pt")
            binary[key]=(head,label,thresholds(y[groups["val"]]==label,p),p)
    spec=dict(primary=chosen,models=locked,classes=classes,thresholds={
        key:{classes[label]:thresholds(y[groups["val"]]==label,p[:,label]) for label in failure}
        for key,p in validation.items()})
    (args.output/"locked.json").write_text(json.dumps(spec,ensure_ascii=False,indent=2))
    output=[]; failures=[]; predictions={}
    for key,info in locked.items():
        net=Fusion(dimensions,info["strategy"],len(classes)).cuda()
        net.load_state_dict(torch.load(args.output/key/"best.pt",weights_only=True))
        start=monotonic()
        test=scores(net,q["test"],z["test"])
        delay=1000*(monotonic()-start)/len(test)
        predictions[key]=test.argmax(1)
        for r,p in (("val",validation[key]),("historical_test",test)):
            mask=groups["test" if r=="historical_test" else r]
            actual=y[mask]
            result=report_probabilities(actual,p,classes,args.output/key/r,frame.loc[mask])
            output.append(dict(**info,role=r,ms_per_feature_row=delay,**result))
            for label in failure:
                row=operating(actual==label,p[:,label],spec["thresholds"][key][classes[label]])
                failures.append(dict(model=key,role=r,label=classes[label],**row))
    for key,(head,label,threshold,p) in binary.items():
        with torch.inference_mode():
            test=head(torch.cat([q["test"],z["test"]],1)).sigmoid().flatten().cpu().numpy()
        for r,score in (("val",p),("test",test)):
            failures.append(dict(model=key,role=r,label=classes[label],
                                 **operating(y[groups[r]]==label,score,threshold)))
    pd.DataFrame(output).to_csv(args.output/"metrics.csv",index=False)
    pd.DataFrame(failures).to_csv(args.output/"failure_thresholds.csv",index=False)
    ytest=y[groups["test"]]
    intervals={}
    for seed in args.seeds:
        intervals[str(seed)]=paired_interval(ytest,predictions[f"{chosen}_ce_{seed}"],
            predictions[f"early_ce_{seed}"],frame.loc[groups["test"],"video_id"],len(classes))
    (args.output/"bootstrap.json").write_text(json.dumps(intervals,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--epochs",type=int,default=12)
    cli.add_argument("--seeds",nargs="+",type=int,default=[42,43])
    run(cli.parse_args())
