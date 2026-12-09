"""Full validation of the frozen modular system and oracle interventions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, f1_score, r2_score, roc_auc_score

from aihub_cnn_finetune import spatial
from aihub_geometry_followup import posterior_distance
from aihub_integrated_inference import RobotInference
from aihub_state_pairs import JOINTS
from aihub_vision_behavior import model_for


def save(table, output, name):
    table = pd.DataFrame(table)
    table.to_csv(output/f"{name}.csv",index=False)
    table.to_parquet(output/f"{name}.parquet",index=False)


def cache_rows(source, ids, keys):
    by_id = {str(key): i for i,key in enumerate(ids)}
    out = {}
    seen = np.zeros(len(ids),dtype=bool)
    for path in sorted(source.glob("*.npz")):
        with np.load(path) as values:
            idx = np.array([by_id.get(str(key),-1) for key in values["frame_id"]])
            keep = idx>=0
            if not keep.any():
                continue
            if seen[idx[keep]].any():
                raise ValueError(f"Duplicate feature rows in {path}")
            seen[idx[keep]]=True
            for key in keys:
                vector = values[key][keep]
                if key not in out:
                    out[key]=np.empty((len(ids),*vector.shape[1:]),dtype=vector.dtype)
                out[key][idx[keep]]=vector
    if not seen.all():
        raise ValueError("Incomplete feature cache")
    return out


def forecast(system,q,features):
    base=system.forest.predict(q)
    x=system.x_scale.transform(np.c_[q,system.pca.transform(features),base])
    return base,base+system.y_scale.inverse_transform(system.correction.predict(x))


def heads(source,name,features,classes):
    path=source/"comparison/behavior"/name
    spec=json.loads((path/"completed.json").read_text())["spec"]
    scale=joblib.load(path/"scaler.joblib")
    model=model_for(features.shape[1],classes,spec["cfg"]).cuda().eval()
    model.load_state_dict(torch.load(path/"weights.pt",map_location="cpu",weights_only=True))
    with torch.inference_mode():
        return model(torch.from_numpy(scale.transform(features).astype(np.float32)).cuda()).softmax(1).cpu().numpy()


def metrics(score, y, rare, videos):
    predicted=score.argmax(1)
    positive=y==rare
    rng=np.random.default_rng(42)
    _,group=np.unique(videos,return_inverse=True)
    parts=pd.Series(np.arange(len(y))).groupby(group).apply(np.asarray).tolist()
    results=[]
    for _ in range(160):
        take=np.concatenate([parts[i] for i in rng.integers(len(parts),size=len(parts))])
        results.append(f1_score(y[take],predicted[take],labels=np.arange(score.shape[1]),average="macro",zero_division=0))
    lo,hi=np.quantile(results,[.025,.975])
    return dict(macro_f1=f1_score(y,predicted,average="macro"),f1_lo=lo,f1_hi=hi,
                failure_ap=average_precision_score(positive,score[:,rare]),failures=int(positive.sum()))


def run(results,weights,output,live):
    output.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    source=results/"extension"
    frame=pd.read_parquet(source/"full_data/frames.parquet")
    val=frame.loc[frame.role.eq("val")].reset_index(drop=True)
    train=frame.loc[frame.role.eq("train")]
    if frame.groupby("video_id").role.nunique().max()!=1:
        raise ValueError("Video split leakage")
    ids=val.frame_id.to_numpy(str)
    q=val[JOINTS].to_numpy(np.float32)
    system=RobotInference(results,weights)
    cache=cache_rows(source/"full_embedding",ids,("rgb","mask","mask_bits","detection_box","detection_found","detection_iou","mask_iou"))
    rgb=cache["rgb"].astype(np.float32)
    pixels=results/"followup/cnn_full/pixels"
    if not np.array_equal(np.load(pixels/"ids.npy"),frame.frame_id.to_numpy(str)):
        raise ValueError("Pixel order mismatch")
    raw=np.load(pixels/"pixels.npy",mmap_mode="r")
    index=np.flatnonzero(frame.role.eq("val"))
    width=val[["width","height"]].to_numpy(np.float32)
    scaled=np.round(width*(640/width.max(1,keepdims=True)))
    pad=np.floor((640-scaled)/2)
    boxes=np.clip((cache["detection_box"]-np.tile(pad,(1,2)))/np.tile(scaled,(1,2))*160,0,160)
    mask=np.unpackbits(cache["mask_bits"],axis=-1).reshape(-1,2,80,80)
    found=cache["detection_found"]
    pred={}
    pose=[]
    for i in range(0,len(val),96):
        j=slice(i,i+96)
        im=torch.from_numpy(raw[index[j]].copy()).cuda().permute(0,3,1,2)
        m=torch.from_numpy(mask[j]).cuda()
        b=torch.from_numpy(boxes[j]).cuda()
        d=torch.from_numpy(found[j]).cuda()
        with torch.inference_mode(),torch.autocast("cuda",torch.float16):
            estimate=system.q_pose.inverse_transform(system.pose(im,m[:,:1],b,d,None).float().cpu().numpy())
            pose.append(estimate)
            for name,q_in in (("measured",q[j]),("estimated",estimate)):
                qt=torch.from_numpy(system.q_action.transform(q_in)).cuda()
                for k,kind in enumerate(("predicted_mask","oracle_mask")):
                    logits=system.fusion(im,m[:,k:k+1],b,d,qt).float().cpu().numpy()
                    pred.setdefault(f"{kind}_{name}",[]).append(logits)
    pose=np.concatenate(pose)
    logit={k:np.concatenate(a) for k,a in pred.items()}
    np.savez_compressed(output/"cached_predictions.npz",frame_id=ids,pose=pose,**logit)
    save(dict(joint=JOINTS,mae=np.abs(pose-q).mean(0),rmse=np.sqrt(np.square(pose-q).mean(0)),
              r2=r2_score(q,pose,multioutput="raw_values"),p95=np.quantile(np.abs(pose-q),.95,axis=0),
              p99=np.quantile(np.abs(pose-q),.99,axis=0)),output,"pose_joints")
    scores={k:torch.from_numpy(v).softmax(1).numpy() for k,v in logit.items()}
    scores["rgb"]=heads(source,"E_rgb_42",rgb,len(system.classes))
    scores["rgb_mask_fixed"]=heads(source,"rgb_mask_42",np.c_[rgb,cache["mask"]].astype(np.float32),len(system.classes))
    scores["rgb_measured_fixed"]=heads(source,"H_fusion_rgb_42",np.c_[q,rgb],len(system.classes))
    scores["rgb_estimated_fixed"]=heads(source,"H_fusion_rgb_42",np.c_[pose,rgb],len(system.classes))
    forest=joblib.load(source/"legacy_refits/random_forest.joblib")
    if list(forest.classes_)!=system.classes:
        raise ValueError("Label order differs")
    scores["joint_measured"]=forest.predict_proba(val[JOINTS])
    scores["joint_estimated"]=forest.predict_proba(pd.DataFrame(pose,columns=JOINTS))
    y=np.array([system.classes.index(t) for t in val.behavior])
    rare=system.classes.index("상품 이송 실패")
    if live:
        started=perf_counter()
        live_scores={k:[] for k in ("measured","estimated")}
        live_pose=[]
        root=source/"full_data/images/val"
        for i in range(0,len(val),32):
            part=ids[i:i+32]
            p,_,out,_=system.infer([root/f"{idx}.jpg" for idx in part],q[i:i+32])
            live_pose.append(p)
            for name in live_scores:
                live_scores[name].append(out[name][0])
            if i%1024==0:
                print("live frames",i,flush=True)
        scores.update({f"live_{k}":np.concatenate(v) for k,v in live_scores.items()})
        np.save(output/"pose_live.npy",np.concatenate(live_pose))
        print("live_seconds",perf_counter()-started,flush=True)
    save([dict(mode=k,rows=len(y),**metrics(s,y,rare,val.video_id.to_numpy())) for k,s in scores.items()],output,"behavior")
    np.savez_compressed(output/"action_scores.npz",frame_id=ids,**scores)
    pairs=pd.read_parquet(source/"pairs/pairs.parquet").query("role=='val'")
    positions=pd.Index(ids).get_indexer(pairs.frame_id_t)
    if (positions<0).any():
        raise ValueError("Endpoint start row not found")
    target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy()
    rows=[]
    for mode,values in [("measured",q),("estimated",pose)]+(
        [("estimated_live",np.load(output/"pose_live.npy"))] if live else []):
        for kind,z in zip(("rf","rf_residual"),forecast(system,values[positions],rgb[positions])):
            rows.append(dict(mode=mode,model=kind,rows=len(z),rmse=np.sqrt(np.square(z-target).mean())))
    for joint,name in enumerate(JOINTS):
        hybrid=pose[positions].copy()
        hybrid[:,joint]=q[positions,joint]
        _,z=forecast(system,hybrid,rgb[positions])
        rows.append(dict(mode=f"oracle_{name}",model="rf_residual",rows=len(z),rmse=np.sqrt(np.square(z-target).mean())))
    save(rows,output,"propagation")
    models=joblib.load(source/"pairs/posture_models.joblib")
    v,z=[models["scaler"].transform(pd.DataFrame(t,columns=JOINTS)) for t in (q,pose)]
    p,g=[models["gmm"].predict_proba(models["pca"].transform(t)[:,:4]) for t in (v,z)]
    km=models["kmeans"]
    gallery=models["scaler"].transform(train[JOINTS])
    tree=cKDTree(gallery)
    ref=tree.query(v,k=20,workers=2)[1]
    ret=tree.query(z,k=20,workers=2)[1]
    save([dict(k=k,rows=len(v),recall=(ref[:,:k,None]==ret[:,None,:k]).any(2).mean(),
                    pose_distance=np.linalg.norm(gallery[ret[:,:k]]-v[:,None],axis=-1).mean(),
                    action_match=(train.behavior.to_numpy()[ret[:,:k]]==val.behavior.to_numpy()[:,None]).mean(),
                    kmeans=(km.predict(v.astype(km.cluster_centers_.dtype))==km.predict(z.astype(km.cluster_centers_.dtype))).mean(),
                    gmm=(p.argmax(1)==g.argmax(1)).mean(),posterior_js=posterior_distance(p,g).mean())
          for k in (1,5,10,20)],output,"retrieval")
    save([dict(rows=len(val),detection_iou=cache["detection_iou"].mean(),mask_iou=cache["mask_iou"].mean(),
                    roi_found=found.mean(),pose_mae=np.abs(pose-q).mean(),r2=r2_score(q,pose),
                    mask_error_pose_correlation=np.corrcoef(1-cache["mask_iou"],np.abs(pose-q).mean(1))[0,1],
                    roi_error_pose_correlation=np.corrcoef(1-cache["detection_iou"],np.abs(pose-q).mean(1))[0,1],
                    seconds=perf_counter()-start)],output,"vision")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("results","weights","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--live",action="store_true")
    run(**vars(p.parse_args()))
