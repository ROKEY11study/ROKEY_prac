"""Compare unlabeled and label-guided embeddings under common clustering protocols."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_fusion_followup import load_rgb
from aihub_state_pairs import FAILURE, JOINTS

METHODS=("autoencoder","instance_contrastive","supervised_contrastive","triplet","proxy_metric")


def objective(kind, net, x, labels, decoder, prototypes):
    a=F.normalize(net(x),dim=1)
    if kind=="autoencoder":
        return F.mse_loss(decoder(net(x)),x)
    if kind=="proxy_metric":
        return F.cross_entropy(a@F.normalize(prototypes,dim=1).T/.12,labels)
    identity=torch.eye(len(a),device=x.device,dtype=torch.bool)
    same=labels[:,None].eq(labels[None,:])
    if kind=="triplet":
        distance=(2.-2.*a@a.T).clamp_min(0)
        far=distance.masked_fill(~(same&~identity),0.).max(1).values
        near=distance.masked_fill(same,5.).min(1).values
        return F.relu(far-near+.3).mean()
    if kind=="instance_contrastive":
        b=F.normalize(net(F.dropout(x,p=.2,training=True)),dim=1)
        return F.cross_entropy(a@b.T/.1,torch.arange(len(x),device=x.device))
    logits=(a@a.T/.1).masked_fill(identity,-1e8)
    mask=same&~identity
    return -((F.log_softmax(logits,1)*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()


def train(kind, x, y, train_mask, epochs, seed, output):
    torch.manual_seed(seed)
    z=torch.from_numpy(x).cuda()
    train_set=torch.as_tensor(np.flatnonzero(train_mask),device="cuda")
    label=torch.tensor(y,device="cuda")
    subnet=nn.Sequential(nn.Linear(z.shape[1],128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,16)).cuda()
    decoder=nn.Sequential(nn.Linear(16,128),nn.GELU(),nn.Linear(128,z.shape[1])).cuda()
    proxies=nn.Parameter(torch.randn(len(np.unique(y[train_mask])),16,device="cuda"))
    optimizer=torch.optim.AdamW([*subnet.parameters(),*decoder.parameters(),proxies],lr=.002)
    trace=[]
    for epoch in range(epochs):
        subnet.train()
        total=0.
        for idx in train_set[torch.randperm(len(train_set),device="cuda")].split(512):
            optimizer.zero_grad(set_to_none=True)
            loss=objective(kind,subnet,z[idx],label[idx],decoder,proxies)
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(idx)
        trace.append((epoch+1,total/len(train_set)))
    torch.save(dict(encoder=subnet.state_dict(),decoder=decoder.state_dict(),proxies=proxies.detach().cpu()),
               output/f"{kind}_{seed}.pt")
    pd.DataFrame(trace,columns=["epoch","train_objective"]).to_csv(output/f"{kind}_{seed}_trace.csv",index=False)
    subnet.eval()
    with torch.inference_mode():
        results=torch.cat([subnet(t) for t in z.split(4096)])
        if kind!="autoencoder":
            results=F.normalize(results,dim=1)
        return results.cpu().numpy()


def summarize(embedding, labels, frame, groups, mode, seed, output):
    rng=np.random.default_rng(42)
    ref=rng.choice(np.flatnonzero(groups["train"]), min(groups["train"].sum(),16000),replace=False)
    eval_ids={r:rng.choice(np.flatnonzero(m),min(m.sum(),4000),replace=False)
              for r,m in groups.items() if r!="train"}
    z=embedding
    km=KMeans(n_clusters=6,n_init=4,random_state=42).fit(z[ref])
    gmm=GaussianMixture(n_components=6,random_state=42,reg_covar=1e-5).fit(z[ref])
    local=ref[:5000]
    nn_ref=NearestNeighbors(n_neighbors=6).fit(z[local])
    distances=nn_ref.kneighbors(z[local],return_distance=True)[0]
    eps=max(float(np.quantile(distances[:,-1],.8)),1e-5)
    db=DBSCAN(eps=eps,min_samples=6).fit(z[local])
    core=None if len(db.components_)==0 else NearestNeighbors(n_neighbors=1).fit(db.components_)
    knn=NearestNeighbors(n_neighbors=9).fit(z[ref])
    rows=[]; distances=[]
    for role,idx in eval_ids.items():
        x=z[idx]; y=labels[idx]
        near=labels[ref][knn.kneighbors(x,return_distance=False)]
        pred=(near[:,:,None]==np.arange(len(np.unique(labels)))).sum(1).argmax(1)
        db_labels=np.full(len(x),-1)
        if core:
            distance,indices=core.kneighbors(x)
            db_labels=np.where(distance[:,0]<=eps,db.labels_[db.core_sample_indices_[indices[:,0]]],-1)
        for name,guess in (("kmeans",km.predict(x)),("gmm",gmm.predict(x)),("dbscan",db_labels)):
            keep=np.flatnonzero(guess!=-1)
            keep=keep[:1500]
            distinct=len(np.unique(guess[keep]))
            score=silhouette_score(x[keep],guess[keep]) if 1<distinct<len(keep) else np.nan
            rows.append(dict(method=mode,seed=seed,role=role,model=name,rows=len(idx),silhouette=score,
                            nmi=normalized_mutual_info_score(y,guess),ari=adjusted_rand_score(y,guess),
                            failure_nmi=normalized_mutual_info_score(frame.behavior.iloc[idx].isin(FAILURE),guess),
                            knn_macro_f1=f1_score(y,pred,average="macro"),
                            noise=(guess==-1).mean()))
        a,b=rng.integers(len(idx),size=(2,20000))
        nonself=a!=b
        distance=np.linalg.norm(x[a]-x[b],axis=1)
        failure=frame.behavior.iloc[idx].isin(FAILURE).to_numpy()
        intra=y[a]==y[b]
        distances.append(dict(method=mode,seed=seed,role=role,
            within=float(distance[nonself&intra].mean()),between=float(distance[nonself&~intra].mean()),
            failure_cross=float(distance[nonself&(failure[a]^failure[b])].mean()),
            failure_within=float(distance[nonself&failure[a]&failure[b]].mean())))
    return rows, distances


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    frame=pd.read_parquet(args.source/"full_data/frames.parquet")
    groups={r:frame.role.eq(r).to_numpy() for r in ("train","val","test")}
    raw=load_rgb(args.source,frame)
    labels=pd.Categorical(frame.behavior).codes.astype(np.int64)
    train_mask=groups["train"]
    data=StandardScaler().fit(raw[train_mask]).transform(raw)
    joints=frame[JOINTS].to_numpy(np.float32)
    experiments=[]
    for name,values in (("joints_pca",joints),("rgb_pca",raw),("fusion_pca",np.column_stack([joints,raw]))):
        standardized=StandardScaler().fit(values[train_mask]).transform(values)
        transform=PCA(n_components=min(16,values.shape[1]),random_state=42).fit(standardized[train_mask])
        experiments.append((name,42,transform.transform(standardized)))
    for kind in METHODS:
        for seed in args.seeds:
            feature=args.output/f"{kind}_{seed}.npy"
            if feature.exists():
                emb=np.load(feature)
            else:
                emb=train(kind,data,labels,train_mask,args.epochs,seed,args.output)
                np.save(feature,emb.astype(np.float16))
                emb=emb.astype(np.float16).astype(np.float32)
            experiments.append((kind,seed,emb.astype(np.float32)))
            print("trained",kind,seed,flush=True)
    metrics,distances=[],[]
    for name,seed,z in experiments:
        m,d=summarize(z,labels,frame,groups,name,seed,args.output)
        metrics.extend(m); distances.extend(d)
        pd.DataFrame(metrics).to_csv(args.output/"metrics.csv",index=False)
        pd.DataFrame(distances).to_csv(args.output/"distances.csv",index=False)
        print("evaluated",name,seed,flush=True)
    (args.output/"protocol.json").write_text(json.dumps(dict(
        trained_only_on="train",labels_used=["supervised_contrastive","triplet","proxy_metric"],
        labels_unused=["rgb_pca","autoencoder","instance_contrastive"],
        evaluation_role_samples=4000,reference_train_samples=16000,dbscan_train_samples=5000),
        indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,43])
    run(parser.parse_args())
