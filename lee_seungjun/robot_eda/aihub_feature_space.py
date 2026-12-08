"""Compare train-fitted visual and joint spaces and paired endpoints."""

import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from aihub_state_pairs import JOINTS, FAILURE, transitions


def arrays(cache):
    stacks = {}
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as data:
            for key in ("frame_id","rgb","mask","mask_bits","mask_iou","detection_iou",
                        "detection_found","mask_found"):
                stacks.setdefault(key, []).append(data[key])
    return {key:np.concatenate(parts) for key,parts in stacks.items()}


def autoencode(train, val, full, out):
    torch.manual_seed(42)
    x=torch.tensor(train,device="cuda",dtype=torch.float32)
    v=torch.tensor(val,device="cuda",dtype=torch.float32)
    net=nn.Sequential(nn.Linear(x.shape[1],32),nn.GELU(),nn.Linear(32,4),nn.Linear(4,32),
                      nn.GELU(),nn.Linear(32,x.shape[1])).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=float("inf")
    trace=[]
    for epoch in range(15):
        for part in torch.randperm(len(x),device="cuda").split(1024):
            opt.zero_grad(set_to_none=True)
            loss=(net(x[part])-x[part]).square().mean()
            loss.backward()
            opt.step()
        with torch.inference_mode():
            value=float((net(v)-v).square().mean())
        trace.append((epoch+1,value))
        if value<best:
            best=value
            state={k:t.detach().cpu().clone() for k,t in net.state_dict().items()}
    net.load_state_dict(state)
    torch.save(state,out/"autoencoder.pt")
    pd.DataFrame(trace,columns=["epoch","validation_mse"]).to_csv(out/"autoencoder.csv",index=False)
    with torch.inference_mode():
        output=np.concatenate([net[:3](t).cpu().numpy() for t in
                               torch.tensor(full,device="cuda",dtype=torch.float32).split(4096)])
        loss=np.concatenate([(net(t)-t).square().mean(1).cpu().numpy() for t in
                             torch.tensor(full,device="cuda",dtype=torch.float32).split(4096)])
    return output,loss


def cluster(z, train, out, rng):
    sample=rng.choice(np.flatnonzero(train), size=min(train.sum(),25000),replace=False)
    db_sample=sample[:min(len(sample),8000)]
    km=KMeans(n_clusters=6,n_init=5,random_state=42).fit(z[sample])
    gmm=GaussianMixture(n_components=6,random_state=42,reg_covar=1e-5).fit(z[sample])
    near=NearestNeighbors(n_neighbors=6).fit(z[db_sample])
    distances,_=near.kneighbors(z[db_sample])
    eps=max(float(np.quantile(distances[:,-1],.80)),1e-5)
    db=DBSCAN(eps=eps,min_samples=6).fit(z[db_sample])
    if len(db.components_):
        neighbor=NearestNeighbors(n_neighbors=1).fit(db.components_)
        distance, index=neighbor.kneighbors(z)
        db_labels=np.where(distance[:,0]<=eps,db.labels_[db.core_sample_indices_[index[:,0]]],-1)
    else:
        db_labels=np.full(len(z),-1)
    joblib.dump(dict(kmeans=km,gmm=gmm,dbscan=db,dbscan_eps=eps),out/"clusters.joblib")
    return dict(kmeans=km.predict(z),gmm=gmm.predict(z),dbscan=db_labels)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for representation autoencoder")
    args.output.mkdir(parents=True, exist_ok=True)
    start=monotonic()
    frame=pd.read_parquet(args.manifest)
    a=arrays(args.cache)
    roles=json.loads((args.cache/"config.json").read_text())["roles"]
    frame=frame[frame.role.isin(roles)].reset_index(drop=True)
    assert np.array_equal(a["frame_id"], frame.frame_id.to_numpy(dtype=str))
    train=frame.role.eq("train").to_numpy()
    val=frame.role.eq("val").to_numpy()
    joints=frame[JOINTS].to_numpy(dtype=np.float32)
    result=frame[["frame_id","video_id","role","behavior"]].copy()
    for key in ("mask_iou","detection_iou","mask_found","detection_found"):
        result[key]=a[key]
    summary=[]
    pairs=pd.read_parquet(args.pairs)
    pair_idx=pd.Series(np.arange(len(frame)),index=frame.frame_id)
    pairs=pairs[pairs.frame_id_t.isin(pair_idx.index) & pairs.frame_id_next.isin(pair_idx.index)].copy()
    first, next_=(pairs[col].map(pair_idx).to_numpy(dtype=int) for col in ("frame_id_t","frame_id_next"))
    first_mask, next_mask=(np.unpackbits(a["mask_bits"][idx,0,:],axis=1).astype(bool)
                          for idx in (first,next_))
    union=(first_mask|next_mask).sum(1)
    pairs["predicted_mask_iou_between_observations"]=(first_mask & next_mask).sum(1)/np.maximum(union,1)
    pairs["mask_available_both"]=a["mask_found"][first]&a["mask_found"][next_]
    del first_mask, next_mask
    first_mask, next_mask=(np.unpackbits(a["mask_bits"][idx,1,:],axis=1).astype(bool)
                          for idx in (first,next_))
    pairs["oracle_mask_iou_between_observations"]=(first_mask & next_mask).sum(1)/np.maximum(
        (first_mask | next_mask).sum(1),1)
    del first_mask, next_mask
    pairs["delta_rgb_embedding_l2"]=np.linalg.norm(a["rgb"][next_].astype(np.float32)-
                                                    a["rgb"][first].astype(np.float32),axis=1)
    pairs["delta_mask_embedding_l2"]=np.linalg.norm(a["mask"][next_].astype(np.float32)-
                                                     a["mask"][first].astype(np.float32),axis=1)
    rng=np.random.default_rng(42)
    for name,raw in (("joints",joints),("rgb",a["rgb"]),("mask",a["mask"]),
                     ("fusion",np.c_[joints,a["rgb"]])):
        out=args.output/name
        out.mkdir(exist_ok=True)
        standard=StandardScaler().fit(raw[train])
        data=standard.transform(raw.astype(np.float32))
        dim=min(data.shape[1],16)
        transform=PCA(n_components=dim,random_state=42).fit(data[train])
        pca=transform.transform(data)
        pd.DataFrame(dict(mean=standard.mean_,variance=standard.var_)).to_csv(out/"moments.csv",index=False)
        np.save(out/"covariance.npy",np.cov(raw[train].astype(np.float32),rowvar=False))
        pd.DataFrame(dict(component=np.arange(1,dim+1),variance=transform.explained_variance_ratio_,
                          cumulative=np.cumsum(transform.explained_variance_ratio_))).to_csv(
                              out/"pca_variance.csv",index=False)
        joblib.dump(dict(scaler=standard,pca=transform),out/"pca.joblib")
        latent, error=autoencode(pca[train],pca[val],pca,out)
        result[f"{name}_ae_error"]=error
        for typ,space in (("pca",pca),("ae",latent)):
            target=out/typ
            target.mkdir(exist_ok=True)
            for method,labels in cluster(space,train,target,rng).items():
                result[f"{name}_{typ}_{method}"]=labels
                p=pairs.assign(cluster_t=labels[first],cluster_next=labels[next_])
                transitions(p,"cluster_t","cluster_next",method,target)
                for role in roles:
                    role_rows=frame.role.eq(role).to_numpy()
                    usable=np.flatnonzero(role_rows & (labels!=-1))
                    chosen=rng.choice(usable,size=min(len(usable),2000),replace=False)
                    distinct=len(np.unique(labels[chosen]))
                    silk=(silhouette_score(space[chosen],labels[chosen])
                          if 1<distinct<len(chosen) else np.nan)
                    behaviors=frame.loc[role_rows,"behavior"]
                    observed=labels[role_rows]
                    summary.append(dict(space=name,encoding=typ,model=method,role=role,
                        silhouette=silk,ari=adjusted_rand_score(behaviors,observed),
                        nmi=normalized_mutual_info_score(behaviors,observed),
                        failure_nmi=normalized_mutual_info_score(behaviors.isin(FAILURE),observed),
                        dbscan_noise_rate=float((observed==-1).mean())))
                pd.crosstab([frame.role,labels],frame.behavior).to_csv(target/f"{method}_behavior.csv")
        print(name,flush=True)
    frame_deltas=[f"delta_{name}" for name in JOINTS]+["delta_rgb_embedding_l2",
                 "delta_mask_embedding_l2","predicted_mask_iou_between_observations",
                 "oracle_mask_iou_between_observations"]
    group=pairs.assign(**{f"delta_{name}":pairs[f"delta_{name}"].abs() for name in JOINTS})
    group.groupby(["role","gap_bin"],observed=True)[frame_deltas].agg(["size","mean","median"]).to_csv(
        args.output/"delta_by_gap.csv")
    result.to_parquet(args.output/"assignments.parquet",index=False)
    pairs.to_parquet(args.output/"paired_visual_changes.parquet",index=False)
    pd.DataFrame(summary).to_csv(args.output/"scores.csv",index=False)
    (args.output/"run.json").write_text(json.dumps(dict(seconds=monotonic()-start,seed=42,
        ae_input="training-fitted PCA scores",dbscan="nearest core point within training-fitted eps",
        clusters_training_sample_max=25000,dbscan_training_sample_max=8000),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","cache","pairs","output"):
        parser.add_argument(key,type=Path)
    run(parser.parse_args())
