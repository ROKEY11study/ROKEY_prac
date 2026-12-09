"""Common-gallery pose retrieval and video-disjoint domain probes."""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import torch

from aihub_geometry_followup import group_keys
from aihub_phase6_baseline import cache_rows, save
from aihub_state_pairs import JOINTS


def visual_top(query,gallery,count):
    g=torch.from_numpy(gallery.astype(np.float32)).cuda()
    q=torch.from_numpy(query.astype(np.float32)).cuda()
    with torch.inference_mode():
        return torch.cat([torch.cdist(x,g).topk(count,largest=False).indices.cpu()
                          for x in q.split(384)]).numpy()


def run(results,output):
    output.mkdir(parents=True,exist_ok=True)
    source=results/"extension"
    frame=pd.read_parquet(source/"full_data/frames.parquet")
    site=frame.role.isin(["train","val"]).to_numpy()
    frame=frame[site].reset_index(drop=True)
    train=frame.role.eq("train").to_numpy()
    val=frame.role.eq("val").to_numpy()
    q=frame[JOINTS].to_numpy(np.float32)
    rgb=cache_rows(source/"full_embedding",frame.frame_id.to_numpy(str),("rgb",))["rgb"].astype(np.float32)
    rng=np.random.default_rng(42)
    ref=rng.choice(np.flatnonzero(train),16000,replace=False)
    query=rng.choice(np.flatnonzero(val),4000,replace=False)
    saved=np.load(results/"phase6/baseline/cached_predictions.npz")
    pos=pd.Index(saved["frame_id"]).get_indexer(frame.frame_id.iloc[query])
    approx=saved["pose"][pos]
    posture=joblib.load(source/"pairs/posture_models.joblib")
    scale=posture["scaler"]
    r=scale.transform(frame[JOINTS].iloc[ref])
    test=scale.transform(frame[JOINTS].iloc[query])
    visual=PCA(n_components=32,random_state=42).fit(rgb[ref])
    rgb_ref,rgb_test=visual.transform(rgb[ref]),visual.transform(rgb[query])
    pose=scale.transform(pd.DataFrame(approx,columns=JOINTS))
    tree=cKDTree(r)
    real=tree.query(test,k=20)[1]
    q_start=perf_counter()
    pose_pool=tree.query(pose,k=100)[1]
    pose_ms=(perf_counter()-q_start)*1000/len(query)
    v_start=perf_counter()
    vision_pool=visual_top(rgb_test,rgb_ref,100)
    vision_ms=(perf_counter()-v_start)*1000/len(query)
    rows=[]
    def reorder(pool,distance):
        rank=np.argsort(distance,axis=1,kind="stable")[:,:20]
        return np.take_along_axis(pool,rank,axis=1)

    pose_vision=reorder(pose_pool,np.linalg.norm(rgb_ref[pose_pool]-rgb_test[:,None],axis=2))
    vision_pose=reorder(vision_pool,np.linalg.norm(r[vision_pool]-pose[:,None],axis=2))
    uncertainty_path=results/"phase6/oof/uncertainty.csv"
    radii=pd.read_csv(uncertainty_path).groupby("joint").width.mean().reindex(JOINTS).to_numpy()
    weights=(radii/scale.scale_).clip(min=1e-4)
    uncertainty_tree=cKDTree(r/weights)
    weighted=uncertainty_tree.query(pose/weights,k=20)[1]
    km=posture["kmeans"]
    a=km.predict(r.astype(km.cluster_centers_.dtype))
    b=km.predict(pose.astype(km.cluster_centers_.dtype))
    allowed=a[pose_pool]==b[:,None]
    constrained=np.where(allowed,np.arange(100),100+np.arange(100))
    clustered=reorder(pose_pool,constrained)
    candidates=(("pose",pose_pool[:,:20],pose_ms),("visual",vision_pool[:,:20],vision_ms),
                ("pose_then_visual",pose_vision,pose_ms),("visual_then_pose",vision_pose,vision_ms),
                ("uncertainty_weighted",weighted,np.nan),("cluster_filtered",clustered,pose_ms))
    for mode,ret,millis in candidates:
        for k in (1,5,10,20):
            error=np.linalg.norm(r[ret[:,:k]]-test[:,None],axis=2)
            rows.append(dict(mode=mode,k=k,rows=len(test),pose_distance=error.mean(),
                             recall_at_k=(ret[:,:k,None]==real[:,None,:k]).any(2).mean(),
                             action_agreement=(frame.behavior.to_numpy()[ref[ret[:,:k]]]==
                                               frame.behavior.to_numpy()[query,None]).mean(),
                             candidate_search_ms=millis))
    save(rows,output,"retrieval")
    pairs=pd.read_parquet(source/"pairs/pairs.parquet").query("role in ['train','val']")
    train_pairs=pairs.role.eq("train").to_numpy()
    source_idx=pd.Index(frame.frame_id).get_indexer(pairs.frame_id_t)
    pdx=pd.Index(saved["frame_id"]).get_indexer(pairs.frame_id_t[~train_pairs])
    end=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    fit_q=scale.transform(frame[JOINTS].iloc[source_idx[train_pairs]])
    trueq=scale.transform(frame[JOINTS].iloc[source_idx[~train_pairs]])
    estimated=scale.transform(pd.DataFrame(saved["pose"][pdx],columns=JOINTS))
    reference=cKDTree(fit_q)
    v_gallery=visual.transform(rgb[source_idx[train_pairs]])
    v_query=visual.transform(rgb[source_idx[~train_pairs]])
    forecast=[]
    visual_set=visual_top(v_query,v_gallery,100)
    for name,coords,d in (("measured",trueq,reference.query(trueq,k=17)[1]),
                          ("estimated",estimated,reference.query(estimated,k=17)[1]),
                          ("visual_then_estimated",estimated,reorder(visual_set,np.linalg.norm(fit_q[visual_set]-estimated[:,None],axis=2))[:,:17])):
        pred=end[train_pairs][d].mean(1)
        forecast.append(dict(mode=name,rows=len(pred),rmse=np.sqrt(np.square(pred-end[~train_pairs]).mean())))
    save(forecast,output,"knn_forecast")

    controls=[]
    for axis,metadata in group_keys(frame).items():
        groups=metadata.fillna("unknown").to_numpy()
        counts=pd.Series(groups[val]).value_counts()
        eligible=counts[counts>=100].index.to_numpy()
        if len(eligible)<3:
            continue
        chosen=rng.choice(eligible,size=min(6,len(eligible)),replace=False)
        for offset,name in enumerate(("development","reserved")):
            selected=chosen[offset::2]
            held=np.isin(groups,selected)
            validation=val & held
            # Both groups are excluded from the learning cohort.
            allowed=train & ~np.isin(groups,chosen)
            sample=rng.choice(np.flatnonzero(allowed),min(48000,allowed.sum()),replace=False)
            for label,inputs in (("rgb",rgb),("rgb_joint",np.c_[rgb,q])):
                sc=StandardScaler().fit(inputs[sample])
                m=SGDClassifier(loss="log_loss",shuffle=True,random_state=42,max_iter=15,tol=None)
                m.fit(sc.transform(inputs[sample]),frame.behavior.iloc[sample])
                y=frame.behavior[validation]
                prediction=m.predict(sc.transform(inputs[validation]))
                controls.append(dict(axis=axis,bucket=name,mode=label,rows=len(y),train_rows=len(sample),
                                     groups=",".join(map(str,selected)),macro_f1=f1_score(y,prediction,average="macro")))
    save(controls,output,"domain_probes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))
