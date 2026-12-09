"""Budgeted nested video-group TPE tuning for the camera endpoint predictor."""
import argparse
import json
from pathlib import Path
from time import monotonic, perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_phase6_baseline import cache_rows, save
from aihub_phase6_oof import folds_pose
from aihub_state_pairs import JOINTS


def rmse(a,b):
    return float(np.sqrt(np.square(a-b).mean()))


def forest_config(trial):
    return dict(n_estimators=trial.suggest_int("n_estimators",48,192,step=24),
                max_depth=trial.suggest_categorical("max_depth",[12,16,22,30,None]),
                min_samples_leaf=trial.suggest_int("min_samples_leaf",1,12,log=True),
                max_features=trial.suggest_float("max_features",.4,1.,step=.1))


def residual_config(trial):
    return dict(width=trial.suggest_categorical("width",[64,128,256]),
                layers=trial.suggest_int("layers",1,3),
                dropout=trial.suggest_float("dropout",0.,.35,step=.05),
                lr=trial.suggest_float("lr",3e-5,.004,log=True),
                weight_decay=trial.suggest_float("weight_decay",1e-7,.01,log=True),
                delta=trial.suggest_float("delta",.15,5.,log=True),
                batch=trial.suggest_categorical("batch",[128,256,512]))


def build_head(cfg,features):
    layers=[]
    for _ in range(cfg["layers"]):
        layers.extend([nn.Linear(features,cfg["width"]),nn.GELU(),nn.Dropout(cfg["dropout"])])
        features=cfg["width"]
    return nn.Sequential(*layers,nn.Linear(features,6))


def fit_head(x,y,xe,reference,target,cfg,seed,epochs,callback=None):
    torch.manual_seed(seed)
    net=build_head(cfg,x.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    amp=torch.amp.GradScaler("cuda")
    x=torch.from_numpy(np.asarray(x,np.float32)).cuda()
    y=torch.from_numpy(np.asarray(y,np.float32)).cuda()
    xe=torch.from_numpy(np.asarray(xe,np.float32)).cuda()
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x),device="cuda").split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.float16):
                loss=F.huber_loss(net(x[idx]).float(),y[idx],delta=cfg["delta"])
            amp.scale(loss).backward()
            amp.step(opt)
            amp.update()
        if callback is not None:
            net.eval()
            with torch.inference_mode():
                callback(epoch,net(xe).cpu().numpy(),reference,target)
    net.eval()
    with torch.inference_mode():
        prediction=net(xe).cpu().numpy()
    return net,prediction,opt.state_dict(),amp.state_dict()


def pair_data(cfg,fold,seed,cache):
    if cache.exists():
        return joblib.load(cache)
    q,rgb,y,group,e,visual,label=fold
    starts=monotonic()
    kwargs=dict(**cfg,n_jobs=5,random_state=seed)
    rf_base=np.empty_like(y)
    for a,b in GroupKFold(3).split(q,groups=group):
        rf_base[b]=RandomForestRegressor(**kwargs).fit(q[a],y[a]).predict(q[b])
    rf=RandomForestRegressor(**kwargs).fit(q,y)
    pca=PCA(n_components=32,random_state=42,svd_solver="randomized").fit(rgb)
    reference=rf.predict(e)
    xf=np.c_[q,pca.transform(rgb),rf_base]
    xe=np.c_[e,pca.transform(visual),reference]
    sc=StandardScaler().fit(xf)
    sy=StandardScaler().fit(y-rf_base)
    bundle=dict(rf=rf,pca=pca,sc=sc,sy=sy,x=sc.transform(xf),y=sy.transform(y-rf_base),
                xe=sc.transform(xe),reference=reference,target=label,seconds=monotonic()-starts)
    temp=cache.with_suffix(".tmp")
    joblib.dump(bundle,temp,compress=3)
    temp.replace(cache)
    return bundle


def prepare(root,output):
    path=output/"development.joblib"
    if path.exists():
        return joblib.load(path)
    source=root/"extension"
    frames=pd.read_parquet(source/"full_data/frames.parquet").query("role=='train'").reset_index(drop=True)
    pairs=pd.read_parquet(source/"pairs/pairs.parquet").query("role=='train'").reset_index(drop=True)
    info=cache_rows(source/"full_embedding",frames.frame_id.to_numpy(str),("roi","rgb"))
    roi,rgb=(info[k].astype(np.float32) for k in ("roi","rgb"))
    joints=frames[JOINTS].to_numpy(np.float32)
    start=pd.Index(frames.frame_id).get_indexer(pairs.frame_id_t)
    if (start<0).any():
        raise ValueError("Missing training frames")
    groups=pairs.video_id.to_numpy()
    target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    dev,held=next(GroupShuffleSplit(n_splits=1,test_size=.18,random_state=71).split(start,groups=groups))
    group_set=lambda idx:set(groups[idx])
    cv=GroupKFold(2)
    splits=[(dev[a],dev[b]) for a,b in cv.split(dev,groups=groups[dev])]+[(dev,held)]
    data=[]
    signatures=[]
    for i,(fit,check) in enumerate(splits):
        if group_set(fit)&group_set(check):
            raise ValueError("Development groups overlap")
        directory=output/f"split_{i}"
        directory.mkdir(exist_ok=True)
        # Restricted pose fitting on frames from the search training videos.
        train_frames=np.flatnonzero(frames.video_id.isin(group_set(fit)))
        test_frames=start[check]
        est,out,_=folds_pose(frames,roi,joints,train_frames,test_frames,72,directory)
        rng=np.random.default_rng(72)
        subset=rng.choice(len(fit),min(14000,len(fit)),replace=False) if i<2 else np.arange(len(fit))
        f=fit[subset]
        data.append((est[start[f]],rgb[start[f]],target[f],groups[f],out,rgb[test_frames],target[check]))
        signatures.extend([dict(split=i,role=role,video_id=video) for role,idx in (("fit",fit),("evaluate",check))
                           for video in sorted(group_set(idx))])
        print("prepared",i,len(f),len(check),flush=True)
    pd.DataFrame(signatures).to_parquet(output/"video_splits.parquet",index=False)
    joblib.dump(data,path,compress=3)
    return data


def run(results,output,trials):
    output.mkdir(parents=True,exist_ok=True)
    data=prepare(results,output)
    uri=f"sqlite:///{output/'optuna.db'}"
    best_rf=dict(n_estimators=48,max_depth=16,min_samples_leaf=3,max_features=1.)
    best_head=dict(width=64,layers=2,dropout=0.,lr=.001,weight_decay=.0001,delta=1.,batch=512)
    rf=optuna.create_study(study_name="rf_video_cv",storage=uri,load_if_exists=True,direction="minimize",
                          sampler=optuna.samplers.TPESampler(seed=42))
    if not rf.trials:
        rf.enqueue_trial(best_rf)
    def forest_trial(trial):
        cfg=forest_config(trial)
        scores=[]
        started=monotonic()
        for q,_,y,_,e,_,label in data[:2]:
            model=RandomForestRegressor(**cfg,n_jobs=5,random_state=42).fit(q,y)
            scores.append(rmse(label,model.predict(e)))
        trial.set_user_attr("seconds",monotonic()-started)
        trial.set_user_attr("fold_scores",scores)
        return np.mean(scores)
    rf.optimize(forest_trial,n_trials=max(0,trials-len(rf.trials)),gc_after_trial=True)
    bases={}
    for name,cfg in (("original",best_rf),("tpe",rf.best_params)):
        bases[name]=[pair_data(cfg,fold,42,output/f"forest_{name}_{i}.joblib") for i,fold in enumerate(data)]
    md=optuna.create_study(study_name="residual_video_cv",storage=uri,load_if_exists=True,direction="minimize",
                          sampler=optuna.samplers.TPESampler(seed=42),
                          pruner=optuna.pruners.MedianPruner(n_startup_trials=6,n_warmup_steps=5,interval_steps=2))
    if not md.trials:
        md.enqueue_trial(best_head)
    def head_trial(trial):
        cfg=residual_config(trial)
        rows=[]
        started=monotonic()
        for index,b in enumerate(bases["tpe"][:2]):
            def cb(epoch,p,reference,target):
                if index==0:
                    trial.report(rmse(target,reference+b["sy"].inverse_transform(p)),epoch)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
            _,p,_,_=fit_head(b["x"],b["y"],b["xe"],b["reference"],b["target"],cfg,42,18,cb)
            rows.append(rmse(b["target"],b["reference"]+b["sy"].inverse_transform(p)))
        trial.set_user_attr("fold_scores",rows)
        trial.set_user_attr("seconds",monotonic()-started)
        return np.mean(rows)
    md.optimize(head_trial,n_trials=max(0,trials-len(md.trials)),gc_after_trial=True)
    for key,study in (("rf_trials",rf),("residual_trials",md)):
        save(study.trials_dataframe(),output,key)
    # Confirmation is reported after the TPE parameters are frozen.
    rows=[]
    for name in ("original","tpe"):
        b=bases[name][-1]
        for kind,cfg in (("fixed",best_head),("tuned",md.best_params)):
            for seed in (42,43):
                _,p,_,_=fit_head(b["x"],b["y"],b["xe"],b["reference"],b["target"],cfg,seed,18)
                rows.append(dict(forest=name,head=kind,seed=seed,split="training_confirmation",
                                 rows=len(p),forest_rmse=rmse(b["target"],b["reference"]),
                                 rmse=rmse(b["target"],b["reference"]+b["sy"].inverse_transform(p))))
    save(rows,output,"confirmation")
    (output/"locked_parameters.json").write_text(json.dumps(
        dict(rf=rf.best_params,residual=md.best_params,rf_cv_rmse=rf.best_value,
             residual_cv_rmse=md.best_value,epochs=18,trials_per_study=trials),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--trials",type=int,default=30)
    run(**vars(p.parse_args()))
