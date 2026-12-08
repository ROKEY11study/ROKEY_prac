"""Conditional endpoint distributions and categorical boosting pilots."""
import argparse
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from aihub_geometry_followup import group_keys
from aihub_state_pairs import JOINTS


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(source / "pairs/pairs.parquet")
    frame = pd.read_parquet(source / "full_data/frames.parquet").set_index("frame_id")
    fit = pairs.role.eq("train").to_numpy()
    val = pairs.role.eq("val").to_numpy()
    test = pairs.role.eq("test").to_numpy()
    q = pairs[[f"{j}_t" for j in JOINTS]].to_numpy(np.float32)
    y = pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    current = frame.loc[pairs.frame_id_t]
    records = []

    def record(mode, gap, role, idx, prediction, started, seed=42, **metrics):
        error = np.abs(prediction-y[idx])
        records.append(dict(mode=mode,gap=gap,role=role,seed=seed,rows=int(idx.sum()),
                            rmse=np.sqrt(np.square(error).mean()),mae=error.mean(),
                            seconds=monotonic()-started, **metrics, **{
                                f"{joint}_rmse":v for joint,v in zip(JOINTS,np.sqrt(np.square(error).mean(axis=0)))}))

    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        print(f"CatBoost unavailable: {exc}", flush=True)
        CatBoostRegressor = None

    for gap in (False, True):
        raw = np.c_[q, pairs.delta_t_raw.to_numpy(np.float32)] if gap else q
        xfit = StandardScaler().fit(raw[fit])
        yfit = StandardScaler().fit(y[fit])
        joblib.dump(dict(x=xfit,y=yfit),output/f"scalers_{int(gap)}.joblib")
        if CatBoostRegressor:
            models = {}
            for mode in ("catboost_joint", "catboost_metadata"):
                start = monotonic()
                data = pd.DataFrame(raw,columns=JOINTS+["gap"] if gap else JOINTS)
                cats = []
                if mode == "catboost_metadata":
                    data["CR"] = group_keys(current)["CR_code"].fillna("unknown").to_numpy()
                    data["product"] = current.object_name.fillna("unknown").to_numpy()
                    cats = ["CR","product"]
                predictions = {}
                for side, role in ((val,"val"),(test,"historical_test")):
                    predictions[role]=[]
                for n,joint in enumerate(JOINTS):
                    path = output / f"{mode}_{int(gap)}_{joint}.cbm"
                    model=CatBoostRegressor(iterations=210,depth=7,learning_rate=.12,random_seed=42,
                                            thread_count=4,verbose=False,allow_writing_files=False)
                    if path.exists():
                        model.load_model(str(path))
                    else:
                        model.fit(data.loc[fit],y[fit,n],cat_features=cats)
                        model.save_model(str(path))
                    predictions["val"].append(model.predict(data.loc[val]))
                    predictions["historical_test"].append(model.predict(data.loc[test]))
                record(mode,gap,"val",val,np.column_stack(predictions["val"]),start)
                models[mode]=(np.column_stack(predictions["historical_test"]),start)
            selected=min(records[-2:],key=lambda row:row["rmse"])["mode"]
            record(selected,gap,"historical_test",test,*models[selected])

        x = torch.tensor(xfit.transform(raw), device="cuda")
        targets = torch.tensor(yfit.transform(y), device="cuda")
        scale = torch.tensor(yfit.scale_,dtype=torch.float32,device="cuda")
        train_idx = torch.as_tensor(np.flatnonzero(fit),device="cuda")
        for seed in (42,43):
            for components in (1,4):
                start = monotonic()
                torch.manual_seed(seed)
                model = nn.Sequential(nn.Linear(raw.shape[1],128),nn.GELU(),nn.Linear(128,128),
                                      nn.GELU(),nn.Linear(128,components*13)).cuda()
                opt = torch.optim.AdamW(model.parameters(),lr=.002)

                def distribution(idx):
                    p = model(x[idx]).reshape(-1,components,13)
                    return p[:,:,0].log_softmax(1),p[:,:,1:7],.04+torch.nn.functional.softplus(p[:,:,7:])

                def nll(logits,mean,stdev,idx):
                    d = torch.distributions.Normal(mean,stdev)
                    logp = d.log_prob(targets[idx,None,:]).sum(-1)
                    return -(logits+logp).logsumexp(1).mean()

                checkpoint = output / f"gaussian_k{components}_{int(gap)}_{seed}.pt"
                if checkpoint.exists():
                    model.load_state_dict(torch.load(checkpoint,weights_only=True)["model"])
                else:
                    for _ in range(15):
                        for idx in train_idx[torch.randperm(len(train_idx),device="cuda")].split(512):
                            opt.zero_grad(set_to_none=True)
                            loss = nll(*distribution(idx),idx)
                            loss.backward()
                            opt.step()
                    pending=checkpoint.with_suffix(".tmp")
                    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),pending)
                    pending.replace(checkpoint)
                model.eval()
                with torch.inference_mode():
                    logits,means,sigma=distribution(val)
                    estimate=(logits.exp()[...,None]*means).sum(1)
                    lo=torch.full_like(estimate,-40)
                    hi=torch.full_like(estimate,40)
                    quantiles=[]
                    for p in (.05,.95):
                        a,b=lo,hi
                        for _ in range(22):
                            mid=(a+b)/2
                            cdf=(logits.exp()[...,None]*torch.special.ndtr((mid[:,None,:]-means)/sigma)).sum(1)
                            a,b=torch.where(cdf<p,mid,a),torch.where(cdf>=p,mid,b)
                        quantiles.append((a+b)/2)
                    coverage=((targets[val]>=quantiles[0])&(targets[val]<=quantiles[1])).float().mean().item()
                    pred=yfit.inverse_transform(estimate.cpu().numpy())
                    record(f"gaussian_k{components}",gap,"val",val,pred,start,seed,
                           nll_native=(nll(logits,means,sigma,val)+scale.log().sum()).item(),
                           coverage90=coverage, interval_width=((quantiles[1]-quantiles[0])*scale).mean().item())
        pd.DataFrame(records).to_csv(output/"results.csv",index=False)
        pd.DataFrame(records).to_parquet(output/"results.parquet",index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
