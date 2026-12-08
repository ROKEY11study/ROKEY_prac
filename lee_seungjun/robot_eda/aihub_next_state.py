"""Forecast the subsequent annotated endpoint using only current observations."""

import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, r2_score)
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from aihub_feature_space import arrays
from aihub_state_pairs import JOINTS


def fit_network(x, y, classification, epochs, seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x["train"].shape[1],128),nn.ReLU(),nn.Dropout(.1),
                      nn.Linear(128,64),nn.ReLU(),nn.Linear(64,y["train"].shape[1])).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    if classification:
        positives=y["train"].sum()
        weight=(len(y["train"])-positives)/positives.clamp_min(1)
        criterion=nn.BCEWithLogitsLoss(pos_weight=weight)
    else:
        criterion=nn.MSELoss()
    amp=torch.amp.GradScaler("cuda")
    selected, best, history = None,float("inf"),[]
    for epoch in range(epochs):
        net.train()
        total=0.
        for idx in torch.randperm(len(x["train"]),device="cuda").split(512):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.float16):
                loss=criterion(net(x["train"][idx]),y["train"][idx])
            amp.scale(loss).backward()
            amp.step(optimizer)
            amp.update()
            total+=float(loss)*len(idx)
        net.eval()
        with torch.inference_mode():
            validation=float(criterion(net(x["val"]),y["val"]))
        history.append(dict(epoch=epoch+1,train_loss=total/len(x["train"]),val_loss=validation))
        if validation<best:
            best=validation
            selected={key:value.detach().cpu().clone() for key,value in net.state_dict().items()}
            checkpoint_epoch=epoch
        if epoch-checkpoint_epoch>=4:
            break
    net.load_state_dict(selected)
    return net, selected, history


def select_threshold(y, score, target_fpr=None):
    if target_fpr is None:
        thresholds=np.unique(np.r_[score, np.nextafter(score.max(),np.inf)])
        return float(max(thresholds,key=lambda t:f1_score(y,score>=t,average="macro")))
    negatives=np.sort(score[~y])[::-1]
    if not len(negatives):
        raise ValueError("Validation lacks negative cases")
    return float(np.nextafter(negatives[int(np.floor(target_fpr*len(negatives)))], np.inf))


def failure_metrics(y, score, threshold):
    pred=score>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[False,True]).ravel()
    return dict(rows=len(y),positives=int(np.sum(y)),macro_f1=f1_score(y,pred,average="macro"),
                recall=tp/max(tp+fn,1),precision=tp/max(tp+fp,1),fpr=fp/max(fp+tn,1),
                pr_auc_ap=average_precision_score(y,score) if y.any() else np.nan)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    args.output.mkdir(exist_ok=False,parents=True)
    pairs=pd.read_parquet(args.pairs)
    a=arrays(args.cache)
    available=pd.Series(np.arange(len(a["frame_id"])),index=a["frame_id"])
    pairs=pairs[pairs.frame_id_t.isin(available.index) & pairs.frame_id_next.isin(available.index)].copy()
    current_idx=pairs.frame_id_t.map(available).to_numpy(dtype=int)
    current_q=pairs[[f"{j}_t" for j in JOINTS]].to_numpy(dtype=np.float32)
    delta=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(dtype=np.float32)
    current_z=a["rgb"][current_idx].astype(np.float32)
    time=pairs[["delta_t_raw"]].to_numpy(dtype=np.float32)
    frame=pd.DataFrame({"q": [6], "rgb":[current_z.shape[1]], "delta_t_raw":[1]})
    frame.to_csv(args.output/"input_dimensions.csv",index=False)
    groups={r:pairs.role.eq(r).to_numpy() for r in ("train","val","test") if pairs.role.eq(r).any()}
    y=pairs.next_failure.to_numpy(dtype=bool)
    y_cont=StandardScaler().fit(delta[groups["train"]])
    target_flags={r:torch.as_tensor(y[m,None],device="cuda",dtype=torch.float32) for r,m in groups.items()}
    target_delta={r:torch.as_tensor(y_cont.transform(delta[m]),device="cuda") for r,m in groups.items()}
    regressions, failures=[],[]
    started=monotonic()
    for role, ids in groups.items():
        diff=delta[ids]
        regressions.append(dict(model="persistence",role=role,seed=42,rows=len(diff),
            mae=np.abs(diff).mean(),rmse=np.sqrt(np.square(diff).mean()),mse=np.square(diff).mean(),
            next_q_r2=r2_score(current_q[ids]+diff,current_q[ids])))
    for name, raw in (("q",current_q),("rgb",current_z),("q_rgb",np.c_[current_q,current_z]),
                       ("q_rgb_gap",np.c_[current_q,current_z,time])):
        scaler=StandardScaler().fit(raw[groups["train"]])
        x={role:torch.as_tensor(scaler.transform(raw[m]),device="cuda") for role,m in groups.items()}
        for seed in args.seeds:
            for classification,target,task in ((False,target_delta,"delta"),(True,target_flags,"failure")):
                out=args.output/f"{task}_{name}_{seed}"
                out.mkdir()
                tic=monotonic()
                torch.cuda.reset_peak_memory_stats()
                net,state,history=fit_network(x,target,classification,args.epochs,seed)
                torch.save(state,out/"weights.pt")
                joblib.dump(dict(input=scaler,target=None if classification else y_cont),out/"scalers.joblib")
                pd.DataFrame(history).to_csv(out/"loss.csv",index=False)
                if classification:
                    with torch.inference_mode():
                        scores={role:net(value).sigmoid().cpu().numpy()[:,0].astype(np.float64)
                                for role,value in x.items() if role!="train"}
                    thresholds={"macro":select_threshold(y[groups["val"]],scores["val"]),
                                "val_fpr_1pct":select_threshold(y[groups["val"]],scores["val"],.01)}
                    (out/"validation_thresholds.json").write_text(json.dumps(thresholds,indent=2))
                    for role,p in scores.items():
                        ids=groups[role]
                        pr,re,th=precision_recall_curve(y[ids],p)
                        pd.DataFrame(dict(precision=pr,recall=re,threshold=np.r_[th,np.nan])).to_csv(
                            out/f"{role}_pr_curve.csv",index=False)
                        for criterion,threshold in thresholds.items():
                            for cohort,selected in (("all",np.ones(len(p),dtype=bool)),
                                                    ("nonfailure_current",~pairs.current_failure.to_numpy()[ids])):
                                if not selected.any():
                                    continue
                                types=pairs.behavior_next.to_numpy()[ids][selected]
                                alarm=p[selected]>=threshold
                                subtype={}
                                for cat,key in (("파지 실패","grasp_recall"),("상품 이송 실패","transfer_recall")):
                                    mask=types==cat
                                    subtype[key]=float(alarm[mask].mean()) if mask.any() else np.nan
                                failures.append(dict(model=name,role=role,seed=seed,threshold=criterion,
                                    cohort=cohort,seconds=monotonic()-tic,**subtype,
                                    **failure_metrics(y[ids][selected],p[selected],threshold)))
                else:
                    for role,ids in groups.items():
                        if role=="train":
                            continue
                        with torch.inference_mode():
                            pred=y_cont.inverse_transform(net(x[role]).cpu().numpy())
                        diff=delta[ids]-pred
                        regressions.append(dict(model=name,role=role,seed=seed,rows=len(diff),
                            mae=np.abs(diff).mean(),rmse=np.sqrt(np.square(diff).mean()),
                            mse=np.square(diff).mean(),next_q_r2=r2_score(
                                current_q[ids]+delta[ids],current_q[ids]+pred),
                            seconds=monotonic()-tic,peak_mib=torch.cuda.max_memory_reserved()/2**20))
                        pd.DataFrame(dict(joint=JOINTS,mae=np.abs(diff).mean(0),
                                          rmse=np.sqrt(np.square(diff).mean(0)))).to_csv(
                                              out/f"{role}_per_joint.csv",index=False)
                print(task,name,seed,flush=True)
    pd.DataFrame(regressions).to_csv(args.output/"delta_metrics.csv",index=False)
    pd.DataFrame(failures).to_csv(args.output/"failure_metrics.csv",index=False)
    (args.output/"run.json").write_text(json.dumps(dict(seconds=monotonic()-started,seed=args.seeds,
        time_semantics="observed gap used as a supplied future observation horizon",
        labels="failure behavior at next observed endpoint",selection="Validation loss only"),indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("pairs","cache","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--epochs",type=int,default=12)
    cli.add_argument("--seeds",type=int,nargs="+",default=[42,43])
    run(cli.parse_args())
