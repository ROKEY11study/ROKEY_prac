"""Neighborhood fidelity, classical endpoint regression, and grouped shift probes."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import rel_entr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, SGDClassifier
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import StandardScaler

from aihub_state_pairs import FAILURE, JOINTS


def posterior_distance(a,b):
    a,b=(np.maximum(x.astype(np.float64),1e-15) for x in (a,b))
    a=a/a.sum(axis=1,keepdims=True)
    b=b/b.sum(axis=1,keepdims=True)
    middle=(a+b)/2
    divergence=(rel_entr(a,middle)+rel_entr(b,middle)).sum(1)/2
    return np.sqrt(np.maximum(divergence,0.))


def geometry(source, out, frame, posture):
    train=frame.role.eq("train")
    sc=posture["scaler"]
    base=sc.transform(frame.loc[train,JOINTS])
    tree=cKDTree(base)
    behavior=frame.loc[train,"behavior"].to_numpy()
    forest=joblib.load(source/"legacy_refits/random_forest.joblib")
    km,gmm,pca=(posture[k] for k in ("kmeans","gmm","pca"))
    moments=[]; strata=[]; confusion=[]
    for seed in (42,43):
        direct=source/f"comparison/regression/rgb_mask_{seed}"
        for role in ("val","test"):
            values=pd.read_parquet(direct/f"{role}_predictions.parquet")
            values=values.merge(frame[["frame_id","behavior"]],how="left",on="frame_id",validate="one_to_one")
            actual=pd.DataFrame(values[[f"actual_{j}" for j in JOINTS]].to_numpy(),columns=JOINTS)
            estimate=pd.DataFrame(values[[f"predicted_{j}" for j in JOINTS]].to_numpy(),columns=JOINTS)
            z,y=[sc.transform(t) for t in (actual,estimate)]
            pc,pred=[pca.transform(t)[:,:4] for t in (z,y)]
            prob,forecast=[gmm.predict_proba(t) for t in (pc,pred)]
            cluster_a,cluster_b=km.predict(z.astype(km.cluster_centers_.dtype)),km.predict(y.astype(km.cluster_centers_.dtype))
            component_a,component_b=prob.argmax(1),forecast.argmax(1)
            rank_reward=np.sort(prob,axis=1)
            gap=rank_reward[:,-1]-rank_reward[:,-2]
            closest,closest_pred=[tree.query(t,k=10,workers=2)[1] for t in (z,y)]
            overlap=np.array([len(np.intersect1d(a,b))/10 for a,b in zip(closest,closest_pred)])
            error=np.abs(actual.to_numpy()-estimate.to_numpy()).mean(1)
            real_knn=behavior[closest[:,0]]
            estimated_knn=behavior[closest_pred[:,0]]
            moments.append(dict(seed=seed,role=role,rows=len(gap),vector_l2=np.linalg.norm(z-y,axis=1).mean(),
                p95_vector_l2=np.quantile(np.linalg.norm(z-y,axis=1),.95),posterior_l1=np.abs(prob-forecast).sum(1).mean(),
                posterior_js=posterior_distance(prob,forecast).mean(),knn_top10_overlap=overlap.mean(),
                knn_top1_equal=(closest[:,0]==closest_pred[:,0]).mean(),
                knn_actual_macro=f1_score(values.behavior,real_knn,average="macro"),
                knn_pred_macro=f1_score(values.behavior,estimated_knn,average="macro"),
                forest_actual_macro=f1_score(values.behavior,forest.predict(actual),average="macro"),
                forest_pred_macro=f1_score(values.behavior,forest.predict(estimate),average="macro"),
                km_match=(cluster_a==cluster_b).mean(),gmm_match=(component_a==component_b).mean()))
            for label, keep in (("posterior_margin_below_0.2",gap<.2),
                                ("posterior_margin_at_least_0.8",gap>=.8),
                                ("failure",values.behavior.isin(FAILURE).to_numpy())):
                if keep.any():
                    strata.append(dict(seed=seed,role=role,stratum=label,rows=int(keep.sum()),
                         mae=error[keep].mean(),gmm_match=(component_a[keep]==component_b[keep]).mean(),
                         km_match=(cluster_a[keep]==cluster_b[keep]).mean(),top10_overlap=overlap[keep].mean()))
            for name,a,b in (("kmeans",cluster_a,cluster_b),("gmm",component_a,component_b)):
                count=pd.DataFrame(dict(actual=a,predicted=b)).value_counts().rename("rows").reset_index()
                confusion.append(count.assign(kind=name,role=role,seed=seed))
    pd.DataFrame(moments).to_csv(out/"neighborhood.csv",index=False)
    pd.DataFrame(strata).to_csv(out/"cluster_margin.csv",index=False)
    pd.concat(confusion).to_csv(out/"cluster_confusion.csv",index=False)


def forecasts(source,out,frame,rgb,posture):
    pairs=pd.read_parquet(source/"pairs/pairs.parquet")
    masks={r:pairs.role.eq(r).to_numpy() for r in ("train","val","test")}
    q=pairs[[f"{j}_t" for j in JOINTS]].to_numpy(np.float32)
    target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    key=pd.Series(np.arange(len(frame)),index=frame.frame_id)
    vision=rgb[pairs.frame_id_t.map(key).to_numpy()]
    gap=pairs[["delta_t_raw"]].to_numpy(np.float32)
    x=StandardScaler().fit(q[masks["train"]]).transform(q)
    full=StandardScaler().fit(np.c_[q,vision,gap][masks["train"]]).transform(np.c_[q,vision,gap])
    z=posture["scaler"].transform(pd.DataFrame(q,columns=JOINTS))
    km=posture["kmeans"].predict(z.astype(posture["kmeans"].cluster_centers_.dtype))
    posterior=posture["gmm"].predict_proba(posture["pca"].transform(z)[:,:4])
    x_train=x[masks["train"]]; y_train=target[masks["train"]]
    fit_start=monotonic()
    models={"linear":LinearRegression().fit(x_train,y_train),
            "random_forest":RandomForestRegressor(n_estimators=48,max_depth=16,n_jobs=2,
                                                min_samples_leaf=3,random_state=42).fit(x_train,y_train),
            "rgb_gap_ridge":Ridge(alpha=1.).fit(full[masks["train"]],y_train)}
    local=cKDTree(x_train)
    train_clusters=km[masks["train"]]
    cluster_models={int(k):Ridge(alpha=1.).fit(x_train[train_clusters==k],y_train[train_clusters==k])
                    for k in np.unique(train_clusters)}
    mixture={k:Ridge(alpha=1.).fit(x_train,y_train,sample_weight=posterior[masks["train"],k])
             for k in range(posterior.shape[1])}
    rows=[]
    for role,m in masks.items():
        if role=="train":
            continue
        xx=x[m]
        local_ids=local.query(xx,k=17,workers=2)[1]
        predicted={name:model.predict(full[m] if name=="rgb_gap_ridge" else xx)
                   for name,model in models.items()}
        predicted["persistence"]=np.zeros_like(target[m])
        predicted["knn"]=y_train[local_ids].mean(1)
        predicted["cluster_ridge"]=np.stack([cluster_models[k].predict(row[None,:])[0]
                                                for k,row in zip(km[m],xx)])
        same=train_clusters[local_ids]==km[m,None]
        safe=np.where(same.any(1,keepdims=True),same,np.ones_like(same))
        predicted["knn_cluster"]=np.einsum("nk,nkj->nj",safe,y_train[local_ids])/safe.sum(1,keepdims=True)
        predicted["mixture_experts"]=sum(posterior[m,k,None]*est.predict(xx) for k,est in mixture.items())
        for name,pred in predicted.items():
            e=np.abs(target[m]-pred)
            rows.append(dict(role=role,name=name,count=len(e),mae=e.mean(),rmse=np.square(e).mean()**.5,
                             r2_next=r2_score(q[m]+target[m],q[m]+pred),p95=np.quantile(e,.95)))
    pd.DataFrame(rows).to_csv(out/"classical_forecast.csv",index=False)
    joblib.dump(dict(models=models,cluster_models=cluster_models,mixture=mixture),out/"forecasters.joblib")
    (out/"forecast_runtime.json").write_text(json.dumps(dict(seconds=monotonic()-fit_start),indent=2))


def group_keys(frame):
    return {"product":frame.object_name,
            "date":frame.video_id.str.extract(r"_(\d{8})\.mp4$")[0],
            "CR_code":frame.video_id.str.extract(r"_(CR\d+)_")[0]}


def size_matched_holdout(out,frame,rgb):
    train=frame.role.eq("train")
    val=frame.role.eq("val")
    groups=pd.read_csv(out/"holdout_groups.csv",dtype={"value":str})
    reference=pd.read_csv(out/"group_holdout.csv").query(
        "regime == 'held_group_removed' and test_slice == 'held_group'").set_index("holdout")
    rows=[]
    for name,values in group_keys(frame).items():
        held=set(groups.loc[groups.type.eq(name),"value"])
        video_sizes=frame.loc[train & values.notna(),"video_id"].value_counts()
        videos=np.random.default_rng(42).permutation(video_sizes.index)
        cut=np.searchsorted(video_sizes.reindex(videos).to_numpy().cumsum(),
                            reference.loc[name,"train_rows"],side="left")+1
        matching=train & frame.video_id.isin(videos[:cut])
        subset=val & values.isin(held)
        scaler=StandardScaler().fit(rgb[matching])
        model=SGDClassifier(loss="log_loss",max_iter=16,tol=None,random_state=42)
        model.fit(scaler.transform(rgb[matching]),frame.loc[matching,"behavior"])
        pred=model.predict(scaler.transform(rgb[subset]))
        rows.append(dict(holdout=name,train_size=int(matching.sum()),val_size=int(subset.sum()),
                         excluded_group_f1=reference.loc[name,"macro_f1"],
                         size_matched_with_group_f1=f1_score(frame.loc[subset,"behavior"],pred,average="macro")))
    pd.DataFrame(rows).to_csv(out/"size_matched_holdout.csv",index=False)


def holdout(out,frame,rgb):
    historical_train=frame.role.eq("train")
    validation=frame.role.eq("val")
    rows=[]; selected=[]
    for name,values in group_keys(frame).items():
        valid=values[historical_train & values.notna()].value_counts()
        choices=sorted(valid.index,key=lambda v:hashlib.sha256(str(v).encode()).hexdigest())
        held=set(choices[:max(1,len(choices)//5)])
        group=values.isin(held)
        fitting=historical_train & values.notna() & ~group
        probe=validation & group
        control=validation & values.notna() & ~group
        # All frames from the same source video remain wholly confined to one role.
        assert not set(frame.loc[fitting,"video_id"])&set(frame.loc[probe,"video_id"])
        selected.extend(dict(type=name,value=v) for v in sorted(held))
        for phase,fit_mask in (("all_train_control",historical_train),("held_group_removed",fitting)):
            scale=StandardScaler().fit(rgb[fit_mask])
            model=SGDClassifier(loss="log_loss",max_iter=16,tol=None,random_state=42)
            model.fit(scale.transform(rgb[fit_mask]),frame.loc[fit_mask,"behavior"])
            for r,idx in (("held_group",probe),("other_group",control)):
                truth=frame.loc[idx,"behavior"]
                pred=model.predict(scale.transform(rgb[idx]))
                rows.append(dict(holdout=name,regime=phase,test_slice=r,train_rows=int(fit_mask.sum()),
                                 val_rows=len(truth),macro_f1=f1_score(truth,pred,average="macro")))
    pd.DataFrame(rows).to_csv(out/"group_holdout.csv",index=False)
    pd.DataFrame(selected).to_csv(out/"holdout_groups.csv",index=False)


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    frame=pd.read_parquet(args.source/"full_data/frames.parquet")
    posture=joblib.load(args.source/"pairs/posture_models.joblib")
    geometry(args.source,args.output,frame,posture)
    from aihub_fusion_followup import load_rgb
    rgb=load_rgb(args.source,frame)
    forecasts(args.source,args.output,frame,rgb,posture)
    holdout(args.output,frame,rgb)
    size_matched_holdout(args.output,frame,rgb)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    main(cli.parse_args())
