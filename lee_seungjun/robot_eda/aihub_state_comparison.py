"""Matched-cohort behavioral baselines, controlled ablations and joint regression."""

import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, r2_score, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from aihub_vision_behavior import BASE, JOINTS, fit, model_for, classification, paired_interval, suggest

VISUALS = ["rgb", "roi", "mask", "foreground", "rgb_mask", "oracle_mask", "oracle_foreground"]


def cached(path, frames):
    identities, blocks = [], {}
    for part in sorted(path.glob("*.npz")):
        with np.load(part) as content:
            identities.append(content["frame_id"])
            for view in VISUALS:
                blocks.setdefault(view, []).append(content[view])
    if not identities or not np.array_equal(np.concatenate(identities), frames.frame_id.to_numpy(dtype=str)):
        raise ValueError("Feature cache IDs do not match the comparison cohort")
    return {view: np.concatenate(values) for view, values in blocks.items()}


def pr_scores(y, scores, classes, output):
    rows = []
    for label, name in enumerate(classes):
        truth = y == label
        score = scores[:, label]
        precision, recall, threshold = precision_recall_curve(truth, score)
        pd.DataFrame({"precision":precision, "recall":recall,
                      "threshold":np.r_[threshold, np.nan]}).to_csv(output/f"pr_{label}.csv", index=False)
        rows.append(dict(behavior=name, support=int(truth.sum()),
                         average_precision=average_precision_score(truth, score)))
    pd.DataFrame(rows).to_csv(output/"average_precision.csv", index=False)


def report_probabilities(y, scores, classes, out, frame):
    out.mkdir(exist_ok=True, parents=True)
    stats = classification(y, scores.argmax(1), classes, out, "metrics", frame)
    pr_scores(y, scores, classes, out)
    return stats


@torch.inference_mode()
def probabilities(net, x):
    started = monotonic()
    with torch.autocast("cuda", torch.float16):
        values = np.concatenate([net(chunk).float().softmax(1).cpu().numpy()
                                 for chunk in x.split(1024)])
    return values, 1000*(monotonic()-started)/len(x)


def train_data(raw, groups):
    scaler = StandardScaler().fit(raw[groups["train"]])
    tensors = {role: torch.from_numpy(scaler.transform(raw[ids]).astype(np.float32)).cuda()
               for role, ids in groups.items()}
    return scaler, tensors


def behavior(args, frames, features, groups):
    labels = sorted(frames.loc[groups["train"], "behavior"].unique().tolist())
    y = np.array([labels.index(x) for x in frames.behavior])
    target = {role: torch.as_tensor(y[ids], device="cuda") for role, ids in groups.items()}
    joints = frames[JOINTS].to_numpy(dtype=np.float32)
    strong = {**BASE, "width":256, "layers":3}
    plans = [
        ("A_softmax", "joints", {**BASE, "widths":[]}),
        ("C_mlp", "joints", {**BASE, "widths":[64,32]}),
        ("D_deep", "joints", strong),
        ("E_rgb", "rgb", strong),
        ("F_roi", "roi", strong),
        ("G_mask", "mask", strong),
        ("H_fusion_rgb", "fusion_rgb", strong),
        ("I_fusion_roi", "fusion_roi", strong),
        ("J_fusion_mask", "fusion_mask", strong),
        ("foreground", "foreground", strong),
        ("rgb_mask", "rgb_mask", strong),
        ("oracle_mask", "oracle_mask", strong),
        ("oracle_foreground", "oracle_foreground", strong),
    ]
    for label, delta in {
        "dropout":{"dropout":.2}, "l2":{"regularization":"l2","decay":.0001},
        "l1":{"regularization":"l1","decay":.00001},
        "adamw":{"regularization":"adamw","decay":.001}, "batchnorm":{"norm":True},
        "class_weight":{"weighted":True}, "focal":{"loss":"focal"},
        "oversample":{"oversample":True}, "scheduler":{"scheduler":True},
    }.items():
        plans.append((f"ablation_{label}", "joints", {**strong, **delta}))

    if args.legacy:
        posture=joblib.load(args.posture_models)
        standardized=posture["scaler"].transform(frames[JOINTS])
        coords=posture["pca"].transform(standardized)[:,:4]
        features["joints_gmm"]=np.c_[joints,posture["gmm"].predict_proba(coords)]
        plans.append(("legacy_gmm_mlp","joints_gmm",{**BASE,"widths":[64,32]}))

    def inputs(view):
        if view == "joints":
            return joints
        if view.startswith("fusion_"):
            return np.concatenate([joints, features[view.removeprefix("fusion_")]], axis=1)
        return features[view]

    root = args.output/"behavior"
    root.mkdir(exist_ok=True)
    scores, predictions, locked = [], {}, {}
    scaler = StandardScaler().fit(joints[groups["train"]])
    xf = {role:scaler.transform(joints[ids]) for role,ids in groups.items()}
    train_y = y[groups["train"]]
    tree = cKDTree(xf["train"])

    def votes(role, k):
        _, neighbors = tree.query(xf[role], k=list(range(1,k+1)), workers=4)
        return (train_y[neighbors][:,:,None] == np.arange(len(labels))).mean(axis=1)

    k = max((1,3,5,9,15,25), key=lambda n:f1_score(y[groups["val"]],votes("val",n).argmax(1),
                                                 average="macro"))
    logistic = LogisticRegression(max_iter=400).fit(xf["train"],train_y)
    joblib.dump({"scaler":scaler,"logistic":logistic,"train_x":xf["train"],
                 "train_y":train_y,"k":k,"classes":labels},root/"classical.joblib")
    classical = {"B_knn":lambda role:votes(role,k), "logistic":lambda role:logistic.predict_proba(xf[role])}
    if args.legacy:
        if not (args.legacy/"finished.json").exists():
            raise ValueError("Legacy refits are incomplete")
        for checkpoint in sorted(args.legacy.glob("*.joblib")):
            tree_model=joblib.load(checkpoint)
            if list(tree_model.classes_) != labels:
                raise ValueError(f"Label mismatch in {checkpoint}")
            classical[checkpoint.stem]=lambda role, estimator=tree_model:estimator.predict_proba(
                frames.loc[groups[role],JOINTS])
    if args.legacy:
        for view in ("rgb","fusion_rgb"):
            raw=inputs(view)
            visual_scaler=StandardScaler().fit(raw[groups["train"]])
            coords=visual_scaler.transform(raw)
            transform=PCA(n_components=16,random_state=42).fit(coords[groups["train"]])
            split_coords={r:torch.tensor(transform.transform(coords[ids]),device="cuda",
                                         dtype=torch.float32) for r,ids in groups.items()}
            def neighbors(role, split=split_coords):
                with torch.inference_mode():
                    return np.concatenate([torch.cdist(chunk,split["train"]).topk(25,largest=False)
                                           .indices.cpu().numpy() for chunk in split[role].split(256)])
            valid_neighbors=neighbors("val")
            visual_k=max((1,3,5,9,15,25),key=lambda n:f1_score(
                y[groups["val"]],(train_y[valid_neighbors[:,:n]][:,:,None]==np.arange(len(labels)))
                .mean(axis=1).argmax(1),average="macro"))
            name=f"knn_{view}"
            def visual_votes(role, infer=neighbors, saved=valid_neighbors, count=visual_k):
                nearest=saved if role=="val" else infer(role)
                return (train_y[nearest[:,:count]][:,:,None]==np.arange(len(labels))).mean(axis=1)
            classical[name]=visual_votes
            joblib.dump(dict(scaler=visual_scaler,pca=transform,k=visual_k,
                             training_features=split_coords["train"].cpu().numpy(),y=train_y),
                        root/f"{name}.joblib")
            locked[name]={"k":visual_k,"pca":16}
    for name, method in classical.items():
        locked.setdefault(name,{"k":k} if name=="B_knn" else {})
        for role in groups.keys()-{"train","test"}:
            tick=monotonic()
            p=method(role)
            latency=1000*(monotonic()-tick)/len(p)
            stats=report_probabilities(y[groups[role]],p,labels,root/name/role,frames.loc[groups[role]])
            scores.append(dict(model=name,seed=42,role=role,latency_ms=latency,**stats))

    def one(name, view, cfg, seed):
        out=root/f"{name}_{seed}"
        cached_run=out/"completed.json"
        if cached_run.exists():
            result=json.loads(cached_run.read_text())
            if result["spec"]["cfg"] != cfg or result["spec"]["view"] != view:
                raise ValueError(f"Checkpoint specification changed: {out}")
            locked[out.name]=result["spec"]
            scores.append(result["metrics"])
            return
        if out.exists():
            out.rename(out.with_name(f"{out.name}.incomplete-{int(monotonic())}"))
        out.mkdir()
        torch.cuda.reset_peak_memory_stats()
        tic=monotonic()
        scale, x=train_data(inputs(view),groups)
        state, _, history, selected=fit([x["train"],x["val"]],[target["train"],target["val"]],
                                       cfg,len(labels),args.epochs,seed)
        net=model_for(x["train"].shape[1],len(labels),cfg).cuda().eval()
        net.load_state_dict(state)
        torch.save(state,out/"weights.pt")
        joblib.dump(scale,out/"scaler.joblib")
        pd.DataFrame(history).to_csv(out/"learning.csv",index=False)
        selected_row=history[selected-1]
        locked[out.name]=dict(view=view,cfg=cfg,seed=seed,epochs=selected)
        p,delay=probabilities(net,x["val"])
        val=report_probabilities(y[groups["val"]],p,labels,out/"val",frames.loc[groups["val"]])
        scores.append(dict(model=name,seed=seed,role="val",seconds=monotonic()-tic,
                           parameters=sum(t.numel() for t in net.parameters()),
                           peak_mib=torch.cuda.max_memory_reserved()/2**20,latency_ms=delay,
                           train_macro_f1=selected_row["train_macro_f1"],**val))
        cached_run.write_text(json.dumps(dict(spec=locked[out.name],metrics=scores[-1]),indent=2))
        pd.DataFrame(scores).to_csv(root/"metrics.csv",index=False)
        print(name,seed,round(val["macro_f1"],4),flush=True)

    for name, view, cfg in plans:
        for seed in args.seeds:
            one(name,view,cfg,seed)
    if args.trials:
        learning=[]
        videos=frames.loc[groups["train"],"video_id"].unique()
        permutation=np.random.default_rng(42).permutation(videos)
        for fraction in (.1,.33):
            chosen=permutation[:round(len(permutation)*fraction)]
            subset=groups["train"] & frames.video_id.isin(chosen).to_numpy()
            for model,view in (("D_deep","joints"),("H_fusion_rgb","fusion_rgb")):
                raw=inputs(view)
                current=StandardScaler().fit(raw[subset])
                data=[torch.tensor(current.transform(raw[ids]).astype(np.float32),device="cuda")
                      for ids in (subset,groups["val"])]
                ys=[torch.tensor(y[ids],device="cuda") for ids in (subset,groups["val"])]
                _,pred,_,ep=fit(data,ys,strong,len(labels),args.epochs,args.seeds[0])
                learning.append(dict(model=model,train_fraction=fraction,train_frames=int(subset.sum()),
                                     validation_macro_f1=f1_score(y[groups["val"]],pred,average="macro"),
                                     epoch=ep))
        pd.DataFrame(learning).to_csv(root/"learning_by_data_size.csv",index=False)
        values=pd.DataFrame(scores).groupby("model")["macro_f1"].mean()
        name=values[values.index.str.contains(r"^[HIJ]_")].idxmax()
        view=next(v for model,v,_ in plans if model == name)
        _, x=train_data(inputs(view),groups)
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42),
                                  pruner=optuna.pruners.MedianPruner(n_warmup_steps=3))
        def objective(trial):
            cfg=suggest(trial)
            _, pred, _, _=fit([x["train"],x["val"]],[target["train"],target["val"]],
                              cfg,len(labels),args.epochs,args.seeds[0],trial)
            return f1_score(y[groups["val"]],pred,average="macro")
        study.optimize(objective,n_trials=args.trials,timeout=420)
        study.trials_dataframe().to_csv(root/"optuna.csv",index=False)
        del x
        for seed in args.seeds:
            one("optuna",view,{**BASE,**study.best_params},seed)
    averaged=pd.DataFrame(scores).groupby("model")["macro_f1"].mean()
    eligible=averaged[~averaged.index.str.startswith(("oracle_","ablation_"))]
    selected=str(eligible.idxmax())
    (root/"locked.json").write_text(json.dumps(dict(models=locked,selected=selected,classes=labels,
                                                   seeds=args.seeds),ensure_ascii=False,indent=2))
    if "test" in groups:
        frame=frames.loc[groups["test"]]
        truth=y[groups["test"]]
        for key,spec in locked.items():
            if key in classical:
                p=classical[key]("test")
            else:
                path=root/key
                scale=joblib.load(path/"scaler.joblib")
                x=torch.tensor(scale.transform(inputs(spec["view"])[groups["test"]]),
                               device="cuda",dtype=torch.float32)
                net=model_for(x.shape[1],len(labels),spec["cfg"]).cuda().eval()
                net.load_state_dict(torch.load(path/"weights.pt",weights_only=True))
                p,_=probabilities(net,x)
            predictions[key]=p.argmax(1)
            result=report_probabilities(truth,p,labels,root/key/"historical_test",frame)
            family,seed=key.rsplit("_",1) if key.rsplit("_",1)[-1].isdigit() else (key,"42")
            scores.append(dict(model=family,seed=int(seed),role="historical_test",**result))
        selected_key=selected if selected in predictions else f"{selected}_{args.seeds[0]}"
        intervals={}
        for reference in ("A_softmax","B_knn","C_mlp","D_deep"):
            baseline=reference if reference in predictions else f"{reference}_{args.seeds[0]}"
            intervals[reference]=paired_interval(truth,predictions[selected_key],predictions[baseline],
                                                 frame.video_id,len(labels))
        (root/"paired_bootstrap.json").write_text(json.dumps(intervals,indent=2))
        contrasts={"H1_depth":("D_deep","C_mlp"),"H2_rgb_added":("H_fusion_rgb","D_deep"),
                   "H3_roi_vs_rgb":("F_roi","E_rgb"),"H4_mask_vs_roi":("G_mask","F_roi"),
                   "H4_fused_mask_vs_roi":("J_fusion_mask","I_fusion_roi"),
                   "H5_joints_added":("H_fusion_rgb","E_rgb"),
                   "H6_class_weight":("ablation_class_weight","D_deep")}
        hypothesis={}
        for title,(candidate,comparison) in contrasts.items():
            for seed in args.seeds:
                first,second=f"{candidate}_{seed}",f"{comparison}_{seed}"
                hypothesis[f"{title}_seed{seed}"]=paired_interval(
                    truth,predictions[first],predictions[second],frame.video_id,len(labels))
        (root/"hypothesis_intervals.json").write_text(json.dumps(hypothesis,indent=2))
    table=pd.DataFrame(scores)
    table.to_csv(root/"metrics.csv",index=False)
    table.groupby(["role","model"])["macro_f1"].agg(["mean","std"]).to_csv(root/"summary.csv")


def regression(args, frames, features, groups):
    root=args.output/"regression"
    root.mkdir(exist_ok=True)
    y=frames[JOINTS].to_numpy(dtype=np.float32)
    target=StandardScaler().fit(y[groups["train"]])
    y_gpu={role:torch.tensor(target.transform(y[ids]),device="cuda") for role,ids in groups.items()}
    posture=joblib.load(args.posture_models)
    centroid_dtype=posture["kmeans"].cluster_centers_.dtype
    def standardized(q):
        return posture["scaler"].transform(pd.DataFrame(q,columns=JOINTS))
    estimator={"kmeans":lambda q:posture["kmeans"].predict(
                   standardized(q).astype(centroid_dtype)),
               "gmm":lambda q:posture["gmm"].predict(posture["pca"].transform(
                   standardized(q))[:,:4])}
    majority={name:int(np.bincount(fn(y[groups["train"]])).argmax()) for name,fn in estimator.items()}
    outcomes=[]
    for view in VISUALS:
        scale,x=train_data(features[view],groups)
        for seed in args.seeds:
            tic=monotonic()
            torch.manual_seed(seed)
            out=root/f"{view}_{seed}"
            if (out/"completed.csv").exists():
                outcomes.extend(pd.read_csv(out/"completed.csv").to_dict(orient="records"))
                continue
            if out.exists():
                out.rename(out.with_name(f"{out.name}.incomplete-{int(monotonic())}"))
            out.mkdir()
            first_row=len(outcomes)
            net=nn.Sequential(nn.Linear(x["train"].shape[1],256),nn.GELU(),nn.Linear(256,128),
                              nn.GELU(),nn.Linear(128,6)).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            loss=nn.MSELoss()
            amp=torch.amp.GradScaler("cuda")
            best, state, best_epoch=float("inf"),None,0
            trace=[]
            torch.cuda.reset_peak_memory_stats()
            for epoch in range(args.epochs):
                net.train()
                train_loss=0.
                for ids in torch.randperm(len(x["train"]),device="cuda").split(512):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        term=loss(net(x["train"][ids]),y_gpu["train"][ids])
                    amp.scale(term).backward()
                    amp.step(opt)
                    amp.update()
                    train_loss+=float(term)*len(ids)
                with torch.inference_mode():
                    net.eval()
                    value=float(loss(net(x["val"]),y_gpu["val"]))
                trace.append(dict(epoch=epoch+1,train_mse=train_loss/len(x["train"]),val_mse=value))
                if value<best:
                    best,state,best_epoch=value,{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch
                if epoch-best_epoch>=4:
                    break
            torch.save(state,out/"weights.pt")
            joblib.dump({"input":scale,"target":target},out/"scalers.joblib")
            pd.DataFrame(trace).to_csv(out/"learning.csv",index=False)
            net.load_state_dict(state)
            for role in groups.keys()-{"train"}:
                with torch.inference_mode():
                    net.eval()
                    pred=target.inverse_transform(net(x[role]).cpu().numpy())
                actual=y[groups[role]]
                diff=actual-pred
                agreements={}
                for key,fn in estimator.items():
                    actual_clusters=fn(actual)
                    agreements[key]=float((actual_clusters==fn(pred)).mean())
                    agreements[f"{key}_training_majority"]=float((actual_clusters==majority[key]).mean())
                values=dict(view=view,seed=seed,role=role,mae=float(np.abs(diff).mean()),
                            mse=float(np.square(diff).mean()),rmse=float(np.sqrt(np.square(diff).mean())),
                            r2=float(r2_score(actual,pred)),epoch=best_epoch+1,seconds=monotonic()-tic,
                            peak_mib=torch.cuda.max_memory_reserved()/2**20,**agreements)
                outcomes.append(values)
                plot,axes=plt.subplots(2,3,figsize=(9,6))
                for i,(joint,ax) in enumerate(zip(JOINTS,axes.ravel())):
                    ax.scatter(actual[::4,i],pred[::4,i],s=1,alpha=.3)
                    ax.set(title=joint,xlabel="Observed",ylabel="Predicted")
                    ax.axline((0,0),slope=1,color="grey",linewidth=.5)
                plot.tight_layout()
                plot.savefig(out/f"{role}_observed_predicted.png")
                plt.close(plot)
                pd.DataFrame({"joint":JOINTS,"mae":np.abs(diff).mean(0),"mse":np.square(diff).mean(0),
                              "rmse":np.sqrt(np.square(diff).mean(0)),
                              "r2":r2_score(actual,pred,multioutput="raw_values")}).to_csv(
                                  out/f"{role}_per_joint.csv",index=False)
                pred_frame=frames.loc[groups[role],["frame_id","video_id"]].copy()
                for i,j in enumerate(JOINTS):
                    pred_frame[f"actual_{j}"],pred_frame[f"predicted_{j}"]=actual[:,i],pred[:,i]
                pred_frame.to_parquet(out/f"{role}_predictions.parquet",index=False)
                pd.DataFrame(outcomes).to_csv(root/"metrics.csv",index=False)
            pd.DataFrame(outcomes[first_row:]).to_csv(out/"completed.csv",index=False)
            print(view,seed,round(best,5),flush=True)
    pd.DataFrame(outcomes).to_csv(root/"metrics.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","cache","posture_models","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--epochs",type=int,default=16)
    cli.add_argument("--seeds",nargs="+",type=int,default=[42,43])
    cli.add_argument("--trials",type=int,default=0)
    cli.add_argument("--legacy",type=Path)
    cli.add_argument("--mode",choices=["behavior","regression"],required=True)
    args=cli.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    frame=pd.read_parquet(args.manifest)
    roles=json.loads((args.cache/"config.json").read_text())["roles"]
    frame=frame[frame.role.isin(roles)].reset_index(drop=True)
    groups={role:frame.role.eq(role).to_numpy() for role in roles}
    arrays=cached(args.cache,frame)
    args.output.mkdir(parents=True,exist_ok=True)
    (behavior if args.mode=="behavior" else regression)(args,frame,arrays,groups)
