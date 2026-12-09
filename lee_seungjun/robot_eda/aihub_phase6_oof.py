"""Video-group OOF pose and noise-aware two-observation forecasting pilots."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from aihub_phase6_baseline import cache_rows, save
from aihub_state_pairs import JOINTS


def folds_pose(frame,features,q,fit,val,seed,output):
    q_oof=np.full_like(q,np.nan)
    predictions=[]
    fold_no=np.full(len(frame),-1)
    for fold,(a,b) in enumerate(GroupKFold(4).split(fit,groups=frame.video_id.iloc[fit])):
        tr,held=fit[a],fit[b]
        if set(frame.video_id.iloc[tr]) & set(frame.video_id.iloc[held]):
            raise ValueError("OOF videos overlap")
        path=output/f"pose_{seed}_fold{fold}.pt"
        torch.manual_seed(seed+fold)
        model=nn.Sequential(nn.Linear(features.shape[1],256),nn.GELU(),nn.Linear(256,128),
                            nn.GELU(),nn.Linear(128,6)).cuda()
        sx,sq=StandardScaler().fit(features[tr]),StandardScaler().fit(q[tr])
        if path.exists():
            state=torch.load(path,weights_only=True,map_location="cpu")
            model.load_state_dict(state["model"])
            sx,sq=joblib.load(path.with_suffix(".joblib"))
        else:
            x=torch.from_numpy(sx.transform(features[tr])).cuda()
            y=torch.from_numpy(sq.transform(q[tr])).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            amp=torch.amp.GradScaler("cuda")
            for _ in range(14):
                for idx in torch.randperm(len(x),device="cuda").split(512):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        loss=F.smooth_l1_loss(model(x[idx]),y[idx],beta=.5)
                    amp.scale(loss).backward()
                    amp.step(opt)
                    amp.update()
            joblib.dump((sx,sq),path.with_suffix(".joblib"))
            tmp=path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=amp.state_dict()),tmp)
            tmp.replace(path)
        model.eval()
        with torch.inference_mode():
            merged=np.r_[held,val]
            x=torch.from_numpy(sx.transform(features[merged])).cuda()
            out=sq.inverse_transform(torch.cat([model(z) for z in x.split(2048)]).cpu().numpy())
        q_oof[held]=out[:len(held)]
        predictions.append(out[len(held):])
        fold_no[held]=fold
    if not np.isfinite(q_oof[fit]).all():
        raise ValueError("Incomplete OOF pose")
    save(pd.DataFrame(q_oof[fit],columns=JOINTS).assign(
        frame_id=frame.frame_id.iloc[fit].to_numpy(),video_id=frame.video_id.iloc[fit].to_numpy(),fold=fold_no[fit]),
         output,f"pose_oof_{seed}")
    return q_oof,np.mean(predictions,axis=0),np.std(predictions,axis=0)


def run(results,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension"
    all_frames=pd.read_parquet(source/"full_data/frames.parquet")
    frame=all_frames.loc[all_frames.role.isin(["train","val"])].reset_index(drop=True)
    features=cache_rows(source/"full_embedding",frame.frame_id.to_numpy(str),("roi","rgb"))
    roi,rgb=(features[k].astype(np.float32) for k in ("roi","rgb"))
    fit=np.flatnonzero(frame.role.eq("train"))
    val=np.flatnonzero(frame.role.eq("val"))
    q=frame[JOINTS].to_numpy(np.float32)
    pair=pd.read_parquet(source/"pairs/pairs.parquet").query("role in ['train','val']").reset_index(drop=True)
    start=pd.Index(frame.frame_id).get_indexer(pair.frame_id_t)
    if (start<0).any() or frame.groupby("video_id").role.nunique().max()!=1:
        raise ValueError("Invalid split")
    tr=pair.role.eq("train").to_numpy()
    va=~tr
    target=pair[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    groups=pair.video_id[tr].to_numpy()
    pca=PCA(n_components=32,svd_solver="randomized",random_state=42).fit(rgb[start[tr]])
    visual=pca.transform(rgb[start])
    joblib.dump(pca,output/"forecast_pca.joblib")
    reference=np.load(results/"phase6/baseline/cached_predictions.npz")
    if not np.array_equal(reference["frame_id"],frame.frame_id.iloc[val].to_numpy(str)):
        raise ValueError("Validation predictions are out of order")
    deployed=reference["pose"]
    rows=[]
    intervals=[]
    for seed in (42,43):
        oof,mean,spread=folds_pose(frame,roi,q,fit,val,seed,output)
        error=oof[fit]-q[fit]
        qref=q[start[tr]]
        e=oof[start[tr]]-qref
        rng=np.random.default_rng(seed)
        noisy_iid=qref+rng.normal(e.mean(0),e.std(0),e.shape)
        noisy_cov=qref+rng.multivariate_normal(e.mean(0),np.cov(e.T),len(e))
        # Empirical noise conditioned on proximity in standardized measured pose.
        from scipy.spatial import cKDTree
        normalizer=StandardScaler().fit(q[fit])
        _,near=cKDTree(normalizer.transform(q[fit])).query(normalizer.transform(qref),k=17,workers=2)
        noisy_local=qref+error[near[np.arange(len(e)),rng.integers(1,17,len(e))]]
        assignment={k:v for k,v in (("clean",qref),("gaussian",noisy_iid),("covariance",noisy_cov),
                                   ("local_empirical",noisy_local),("oof",oof[start[tr]]),
                                   ("mixed",np.where(rng.random((len(e),1))<.5,qref,oof[start[tr]])))}
        positions=pd.Index(frame.frame_id.iloc[val]).get_indexer(pair.frame_id_t[va])
        np.savez_compressed(output/f"pose_val_{seed}.npz",frame_id=frame.frame_id.iloc[val].to_numpy(str),
                            estimate=mean,disagreement=spread)
        # Group-held calibration from Training OOF errors. Exchangeability beyond this cohort is unverified.
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(fit,groups=frame.video_id.iloc[fit]))
        cal=pd.DataFrame(np.abs(error[b])).assign(video=frame.video_id.iloc[fit[b]].to_numpy()).groupby("video").max()
        level=min(1.,np.ceil(.9*(len(cal)+1))/len(cal))
        radius=np.quantile(cal.to_numpy(),level,axis=0,method="higher")
        ev=np.abs(mean-q[val])
        for k,name in enumerate(JOINTS):
            intervals.append(dict(seed=seed,joint=name,mae=ev[:,k].mean(),width=2*radius[k],
                                  coverage=(ev[:,k]<=radius[k]).mean(),
                                  disagreement_error_corr=np.corrcoef(spread[:,k],ev[:,k])[0,1]))
        for mode,coords in assignment.items():
            path=output/f"forecast_{mode}_{seed}.joblib"
            if path.exists():
                forest,sc,head,sy=joblib.load(path)
            else:
                base_oof=np.empty_like(target[tr])
                cfg=dict(n_estimators=48,max_depth=16,min_samples_leaf=3,n_jobs=4,random_state=seed)
                for a,b in GroupKFold(4).split(coords,groups=groups):
                    base_oof[b]=RandomForestRegressor(**cfg).fit(coords[a],target[tr][a]).predict(coords[b])
                forest=RandomForestRegressor(**cfg).fit(coords,target[tr])
                inputs=np.c_[coords,visual[tr],base_oof]
                sc=StandardScaler().fit(inputs)
                sy=StandardScaler().fit(target[tr]-base_oof)
                head=MLPRegressor(hidden_layer_sizes=(64,32),max_iter=30,batch_size=512,
                                  random_state=seed,tol=0.).fit(sc.transform(inputs),sy.transform(target[tr]-base_oof))
                tmp=path.with_suffix(".tmp")
                joblib.dump((forest,sc,head,sy),tmp,compress=3)
                tmp.replace(path)
            for sensor,current in (("measured",q[start[va]]),("deployed_roi",deployed[positions]),
                                    ("matched_roi",mean[positions])):
                base=forest.predict(current)
                pred=base+sy.inverse_transform(head.predict(sc.transform(np.c_[current,visual[va],base])))
                for model,p in (("rf",base),("rf_residual",pred)):
                    er=np.abs(p-target[va])
                    rows.append(dict(seed=seed,train_mode=mode,sensor=sensor,model=model,rows=len(er),
                                     rmse=np.sqrt(np.square(er).mean()),mae=er.mean()))
            print(seed,mode,flush=True)
            save(rows,output,"forecasts")
        save(intervals,output,"uncertainty")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
