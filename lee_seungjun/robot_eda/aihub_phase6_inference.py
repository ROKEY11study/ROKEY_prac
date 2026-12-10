"""Manifest-driven perception API with a camera-specific endpoint model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

from aihub_phase6_baseline import save
from aihub_state_pairs import JOINTS

import _runtime_compat  # Add sibling packages for historical script invocations.
from runtime.inference.robot import (
    RobotObservations as Phase6Inference,
    SingleDecodeRobot, camera_forecast, failure_head, future_score,
)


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
