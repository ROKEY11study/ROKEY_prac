"""Manifest-driven perception API with a camera-specific endpoint model."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

from aihub_integrated_inference import RobotInference
from aihub_phase6_baseline import save
from aihub_state_pairs import JOINTS


def camera_forecast(models,pca,q,rgb):
    v=pca.transform(rgb)
    estimates=[]
    for forest,sc,head,sy in models:
        base=forest.predict(q)
        estimates.append(base+sy.inverse_transform(head.predict(sc.transform(np.c_[q,v,base]))))
    return np.mean(estimates,axis=0)


def failure_head(path):
    state=torch.load(path/"weights.pt",weights_only=True,map_location="cpu")
    width=state["0.weight"].shape[1]
    model=torch.nn.Sequential(torch.nn.Linear(width,128),torch.nn.ReLU(),torch.nn.Dropout(.1),
                              torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Linear(64,1))
    model.load_state_dict(state)
    model.eval()
    return model,joblib.load(path/"scalers.joblib")["input"]


def future_score(model,q,features):
    network,scale=model
    inputs=features if q is None else np.c_[q,features]
    with torch.inference_mode():
        return network(torch.from_numpy(scale.transform(inputs).astype(np.float32))).sigmoid().numpy()[:,0]


def make_manifest(results,weights,output):
    source=results/"extension"
    oof=results/"phase6/oof"
    root=results/"phase6"
    live=np.load(root/"live/predictions.npz")
    pairs=pd.read_parquet(source/"pairs/pairs.parquet").query("role=='val'").reset_index(drop=True)
    frames=pd.read_parquet(source/"full_data/frames.parquet")
    actual=frames.loc[frames.role.eq("val")]
    if not np.array_equal(actual.frame_id.to_numpy(str),live["frame_id"]):
        raise ValueError("Live pose manifest mismatch")
    ids=pairs.frame_id_t.to_numpy(str)
    vox=pd.Index(live["frame_id"]).get_indexer(ids)
    if (vox<0).any():
        raise ValueError("Live predictions missing endpoint starts")
    rgb_file=output/"live_endpoint_features.npz"
    if rgb_file.exists():
        with np.load(rgb_file) as z:
            if not np.array_equal(z["frame_id"],ids):
                raise ValueError("Endpoint features are out of order")
            rgb=z["rgb"]
    else:
        runner=SingleDecodeRobot(results,weights)
        root=source/"full_data/images/val"
        parts=[]
        for current in np.array_split(ids,int(np.ceil(len(ids)/32))):
            *_,details=runner.infer([root/f"{idx}.jpg" for idx in current],details=True)
            parts.append(details["embeddings"])
        rgb=np.concatenate(parts)
        np.savez_compressed(rgb_file,frame_id=ids,rgb=rgb)
    q=pairs[[f"{j}_t" for j in JOINTS]].to_numpy(np.float32)
    pose=live["pose"][vox]
    target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    pca=joblib.load(oof/"forecast_pca.joblib")
    # Lock sensor routes on the cached-ROI validation protocol before reading live results.
    ranking=pd.read_csv(oof/"forecasts.csv").query("model == 'rf_residual' and sensor == 'deployed_roi'")
    selected=ranking.groupby("train_mode").rmse.mean().idxmin()
    paths=[oof/f"forecast_{selected}_{seed}.joblib" for seed in (42,43)]
    adapted=camera_forecast([joblib.load(p) for p in paths],pca,pose,rgb)
    records=[dict(mode=name,rows=len(target),rmse=np.sqrt(np.square(pred-target).mean()),
                  mae=np.abs(pred-target).mean())
             for name,pred in (("live_measured_modular",live["delta_measured"][vox]),
                               ("live_camera_modular",live["delta_estimated"][vox]),
                               ("camera_adapted_live",adapted))]
    rng=np.random.default_rng(42)
    for group in records:
        context=group["mode"]
        pred={"live_measured_modular":live["delta_measured"][vox],
              "live_camera_modular":live["delta_estimated"][vox],
              "camera_adapted_live":adapted}[context]
        errors=np.square(pred-target)
        blocks=pairs.assign(i=np.arange(len(pairs))).groupby("video_id").i.apply(np.asarray).tolist()
        trials=[]
        for _ in range(300):
            i=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
            trials.append(np.sqrt(errors[i].mean()))
        group["rmse_lo"],group["rmse_hi"]=np.quantile(trials,[.025,.975])
    save(records,output,"updated_forecast")
    original=np.square(live["delta_estimated"][vox]-target).mean(1)
    improved=np.square(adapted-target).mean(1)
    blocks=pairs.assign(i=np.arange(len(pairs))).groupby("video_id").i.apply(np.asarray).tolist()
    delta=[]
    for _ in range(1000):
        take=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        delta.append(np.sqrt(original[take].mean())-np.sqrt(improved[take].mean()))
    low,high=np.quantile(delta,[.025,.975])
    save([dict(baseline_minus_adapted=np.sqrt(original.mean())-np.sqrt(improved.mean()),
               rmse_gain_lo=low,rmse_gain_hi=high,video_groups=len(blocks))],output,"paired_gain")
    pd.DataFrame(dict(video_id=pairs.video_id,frame_id=pairs.frame_id_t,
                      baseline_mse=original,adapted_mse=improved)).to_parquet(output/"endpoint_errors.parquet",index=False)

    failure_paths={mode:source/"next_state"/name for mode,name in
                   (("camera","failure_rgb_42"),("measured","failure_q_rgb_42"),("estimated","failure_q_rgb_42"))}
    truth=pairs.next_failure.to_numpy(bool)
    pair_groups=pd.unique(pairs.video_id)
    rng=np.random.default_rng(83)
    calibration_video=rng.choice(pair_groups,len(pair_groups)//2,replace=False)
    cal_pair=pairs.video_id.isin(calibration_video).to_numpy()
    calibration_models={}
    controls=[]
    for mode,path,state in (("camera",failure_paths["camera"],None),
                            ("estimated",failure_paths["estimated"],pose),
                            ("measured",failure_paths["measured"],q)):
        raw=future_score(failure_head(path),state,rgb)
        controls.append(dict(mode=mode,cohort="all_raw",rows=len(truth),positives=int(truth.sum()),
                             ap=average_precision_score(truth,raw),brier=brier_score_loss(truth,raw)))
        if not truth[cal_pair].any() or truth[cal_pair].all() or not truth[~cal_pair].any():
            continue
        score=np.log(np.clip(raw,1e-6,1-1e-6)/np.clip(1-raw,1e-6,1))[:,None]
        calibration=LogisticRegression().fit(score[cal_pair],truth[cal_pair])
        calibration_models[mode]=calibration
        for method,effective in (("reserved_raw",raw[~cal_pair]),
                                 ("reserved_platt",calibration.predict_proba(score[~cal_pair])[:,1])):
            actual_truth=truth[~cal_pair]
            controls.append(dict(mode=mode,cohort=method,rows=len(actual_truth),positives=int(actual_truth.sum()),
                                 ap=average_precision_score(actual_truth,effective),brier=brier_score_loss(actual_truth,effective)))
    calibrators=output/"failure_calibration.joblib"
    joblib.dump(calibration_models,calibrators)
    save(controls,output,"future_failure")
    # Training-only fold-generated residual quantiles provide an approximate interval
    # for the OOF head. Recalibrate the deployed ROI on disjoint Validation videos.
    rng=np.random.default_rng(43)
    groups=pd.unique(actual.video_id)
    cal_ids=rng.choice(groups,len(groups)//2,replace=False)
    cal=actual.video_id.isin(cal_ids).to_numpy()
    errors=np.abs(live["pose"]-actual[JOINTS].to_numpy(np.float32))
    maxima=pd.DataFrame(errors[cal]).assign(video=actual.video_id[cal].to_numpy()).groupby("video").max().to_numpy()
    rank=min(len(maxima),int(np.ceil(.9*(len(maxima)+1))))-1
    radius=np.sort(maxima,axis=0)[rank]
    keep=~cal
    save(dict(joint=JOINTS,calibration_frames=int(cal.sum()),evaluation_frames=int(keep.sum()),width=radius*2,
              frame_coverage=(errors[keep]<=radius).mean(0)),output,"deployed_uncertainty")
    action=results/"followup/cnn_full/action"
    manifest=dict(schema=1,results=str(results),weights=str(weights),camera_forecasters=list(map(str,paths)),
                  camera_pca=str(oof/"forecast_pca.joblib"),camera_mode=selected,
                  gallery_manifest=str(source/"full_data/frames.parquet"),
                  posture=str(source/"pairs/posture_models.joblib"),
                  future_failure={k:str(v) for k,v in failure_paths.items() if k!="estimated"},
                  failure_calibrators=str(calibrators),pose_interval_half_width=radius.tolist(),interval_protocol="90% per-joint group-max, group-held Validation",
                  behavior_checkpoint=str(action/"resnet18_partial_joints_rgb_mask_42/best.pt"),
                  segmentation_checkpoint=str(source/"full_seg/fit/weights/best.pt"),
                  pose_checkpoint=str(results/"phase4/j6/smooth_l1.pt"),
                  measured_forecaster=str(results/"phase4/residual/gap0.joblib"),
                  measured_pca=str(results/"phase4/residual/pca.joblib"),
                  observation_horizon="next annotated endpoint, observation gap unsupplied")
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


class SingleDecodeRobot(RobotInference):
    """Match the original PIL transforms with one decode per input."""

    def prepare(self, paths):
        canvas,whole,bounds,small=[],[],[],[]
        for file in paths:
            with Image.open(file) as source:
                image=source.convert("RGB")
            width,height=image.size
            ratio=640/max(width,height)
            size=(round(width*ratio),round(height*ratio))
            left,top=((640-x)//2 for x in size)
            square=Image.new("RGB",(640,640),(114,114,114))
            square.paste(image.resize(size,Image.Resampling.BILINEAR),(left,top))
            canvas.append(np.asarray(square))
            whole.append(np.asarray(image.resize((224,224),Image.Resampling.BILINEAR)))
            small.append(np.asarray(image.resize((160,160),Image.Resampling.BILINEAR)))
            bounds.append([left,top,left+size[0],top+size[1]])

        def tensor(images):
            return torch.from_numpy(np.stack(images)).permute(0,3,1,2).cuda()

        return (tensor(canvas).float().div_(255),tensor(whole).float().div_(255),
                torch.tensor(bounds,device="cuda"),tensor(small))


class Phase6Inference:
    """Upload-independent local API for measured, partial and missing joint sensors."""
    def __init__(self,manifest):
        self.cfg=json.loads(Path(manifest).read_text())
        self.model=SingleDecodeRobot(Path(self.cfg["results"]),Path(self.cfg["weights"]))
        self.alt=[joblib.load(p) for p in self.cfg["camera_forecasters"]]
        self.pca=joblib.load(self.cfg["camera_pca"])
        self.posture=joblib.load(self.cfg["posture"])
        data=pd.read_parquet(self.cfg["gallery_manifest"])
        self.gallery=data.loc[data.role.eq("train")].reset_index(drop=True)
        self.tree=cKDTree(self.posture["scaler"].transform(self.gallery[JOINTS]))
        self.future={k:failure_head(Path(p)) for k,p in self.cfg["future_failure"].items()}
        self.calibration=joblib.load(self.cfg["failure_calibrators"])

    def predict(self,path,joints=None):
        started=perf_counter()
        j=None if joints is None else np.asarray(joints,dtype=np.float32)
        if j is not None and (j.shape!=(6,) or np.isinf(j).any()):
            raise ValueError("Expected six ordered joint values (NaN for unavailable)")
        available=np.zeros(6,dtype=bool) if j is None else np.isfinite(j)
        fully_measured=bool(available.all())
        values=j[None] if fully_measured else None
        pose,rgb,out,found,detail=self.model.infer([Path(path).resolve()],values,details=True)
        effective=pose[0].copy()
        if j is not None:
            effective[available]=j[available]
        if fully_measured:
            scores,delta=out["measured"]
            scores,delta=scores[0],delta[0]
        else:
            scores=out["estimated"][0][0] if found[0] else rgb[0]
            # Partial observed joints are surfaced, while the camera endpoint model uses
            # the same all-estimated representation on which it was validated.
            delta=camera_forecast(self.alt,self.pca,pose,detail["embeddings"])[0]
        point=effective if fully_measured else pose[0]
        input_frame=pd.DataFrame([point],columns=JOINTS)
        standard=self.posture["scaler"].transform(input_frame)
        km=self.posture["kmeans"]
        cluster=int(km.predict(standard.astype(km.cluster_centers_.dtype))[0])
        posterior=self.posture["gmm"].predict_proba(self.posture["pca"].transform(standard)[:,:4])[0]
        dist,near=self.tree.query(standard,k=5)
        mask=detail["masks"][0]
        flat=mask.ravel(order="C").astype(np.uint8)
        edges=np.flatnonzero(np.diff(np.r_[0,flat,0]))
        runs=np.column_stack([edges[::2],edges[1::2]-edges[::2]])
        radius=np.asarray(self.cfg["pose_interval_half_width"])
        future_mode="measured" if fully_measured else "camera"
        future=future_score(self.future[future_mode],values,detail["embeddings"])[0]
        calibrated=None
        if future_mode in self.calibration:
            f=np.clip(future,1e-6,1-1e-6)
            calibrated=float(self.calibration[future_mode].predict_proba([[np.log(f/(1-f))]])[0,1])
        answer=dict(behavior=self.model.classes[scores.argmax()],
                    behavior_probabilities=dict(zip(self.model.classes,scores.astype(float))),
                    current_failure_score=float(sum(scores[self.model.classes.index(k)] for k in ("파지 실패","상품 이송 실패"))),
                    transfer_failure_score=float(scores[self.model.classes.index("상품 이송 실패")]),
                    future_failure_score=float(future),future_failure_calibrated=calibrated,future_failure_input=future_mode,
                    vision=dict(roi_found=bool(found[0]),mask_found=bool(detail["mask_found"][0]),
                                box_xyxy_normalized=detail["boxes"][0].tolist() if found[0] else None,
                                mask=dict(shape=list(mask.shape),order="row-major",foreground_runs=runs.tolist())),
                    joints=dict(order=JOINTS,estimate=pose[0].tolist(),reported=effective.tolist(),
                                interval90=np.c_[pose[0]-radius,pose[0]+radius].tolist()),
                    posture=dict(kmeans=cluster,gmm=int(posterior.argmax()),gmm_posterior=posterior.tolist(),
                                 neighbors=[dict(frame_id=str(self.gallery.frame_id.iloc[i]),distance=float(d))
                                            for i,d in zip(near[0],dist[0])]),
                    joint_delta=delta.tolist(),next_joints=(point+delta).tolist(),
                    sensor=dict(available=available.tolist(),model_route="measured" if fully_measured else "camera",
                                partial_values_used_in_prediction=False),
                    horizon=self.cfg["observation_horizon"])
        torch.cuda.synchronize()
        answer["latency_ms"]=(perf_counter()-started)*1000
        return answer


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    build=sub.add_parser("build")
    for k in ("results","weights","output"):
        build.add_argument(k,type=Path)
    run=sub.add_parser("predict")
    run.add_argument("manifest",type=Path)
    run.add_argument("image",type=Path)
    run.add_argument("--joints",nargs=6,type=float)
    args=p.parse_args()
    if args.command=="build":
        args.output.mkdir(parents=True,exist_ok=True)
        make_manifest(args.results,args.weights,args.output)
    else:
        print(json.dumps(Phase6Inference(args.manifest).predict(args.image,args.joints),
                         ensure_ascii=False,indent=2,allow_nan=False))
