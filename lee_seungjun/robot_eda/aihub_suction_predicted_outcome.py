"""Score recorded outcomes from inference-available product cues."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_suction_calibration import probability_logit, reliability, training_partition


def train_mlp(fit, labels, apply, loss_name):
    normalizer = StandardScaler().fit(fit)
    x = torch.tensor(normalizer.transform(fit), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    weight = y.numel() / (2*torch.bincount(y.long()))[y.long()]
    for _ in range(20):
        order = torch.multinomial(weight, len(x), replacement=True) if loss_name == "sampling" else torch.randperm(len(x))
        for subset in order.split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[subset]).squeeze(1)
            target = y[subset]
            terms = F.binary_cross_entropy_with_logits(logits,target,reduction="none")
            if loss_name == "weighted":
                terms = terms * weight[subset]
            elif loss_name == "focal":
                terms = terms * weight[subset] * (1 - torch.exp(-terms)).square()
            terms.mean().backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        return model(torch.tensor(normalizer.transform(apply),dtype=torch.float32)).sigmoid().numpy().ravel()


def run(output, extended=False):
    torch.set_num_threads(2)
    source = output / "predicted_offline_context"
    destination = output / ("predicted_outcome_extended" if extended else "predicted_outcome_verified")
    destination.mkdir(exist_ok=True)
    features = pd.read_parquet(source / "predicted_product_features.parquet")
    cohort = pd.read_parquet(source / "cohort.parquet")
    truth = pd.read_parquet(output / "manifest_rgbd_verified.parquet",columns=["sample_id","grasp_success"])
    data=cohort.merge(features,on="sample_id",validate="one_to_one").merge(truth,on="sample_id",validate="one_to_one")
    if not data.grasp_success.isin([0,1]).all():
        raise ValueError("Outcome scoring requires binary labeled recorded attempts")
    train=data.loc[data.role.eq("train")].reset_index(drop=True)
    val=data.loc[data.role.eq("val")].reset_index(drop=True)
    subsets=[train.iloc[ids] for ids in training_partition(train)]
    fit, calibrate, operating, held = subsets + [val]
    groups=[set(x.group_id) for x in (fit,calibrate,operating,held)]
    if len(set.union(*groups)) != sum(map(len,groups)):
        raise ValueError("Fit, calibration, threshold selection and evaluation groups overlap")
    combined=pd.concat([calibrate,operating,held],ignore_index=True)
    labels=fit.grasp_success.to_numpy(int)
    probability_cuts=[len(calibrate),len(calibrate)+len(operating)]
    current=["prod_mask","prod_point","prod_axis","prod_surface"]
    variants={"global_rgb":["prod_rgb"],"global_rgbd":["prod_rgb","prod_depth"],
              "predicted_candidate":current,"combined_rgbd_candidate":["prod_rgb","prod_depth",*current]}
    if extended:
        from catboost import CatBoostClassifier

        variants.update(predicted_mask=["prod_mask"], predicted_point_axis=["prod_point", "prod_axis"],
                        local_surface=["prod_surface"], global_depth=["prod_depth"])
    models = {"prior":np.full(len(combined),labels.mean())}
    for modality, fields in variants.items():
        a=np.column_stack([np.stack(fit[k]) for k in fields])
        b=np.column_stack([np.stack(combined[k]) for k in fields])
        for family, estimator in (
                ("logistic",make_pipeline(StandardScaler(),LogisticRegression(max_iter=350))),
                ("forest",RandomForestClassifier(n_estimators=96,n_jobs=2,min_samples_leaf=12,random_state=42))):
            models[f"{family}/{modality}"]=estimator.fit(a,labels).predict_proba(b)[:,1]
        if modality == "combined_rgbd_candidate":
            for loss in (("unweighted","weighted","focal","sampling") if extended else ("unweighted","weighted","focal")):
                models[f"mlp_{loss}/{modality}"]=train_mlp(a,labels,b,loss)
        if extended:
            classifier = CatBoostClassifier(iterations=200, depth=5, learning_rate=.04, thread_count=3,
                                            random_seed=42, verbose=False, allow_writing_files=False)
            models[f"catboost/{modality}"] = classifier.fit(a, labels).predict_proba(b)[:, 1]
            if modality == "combined_rgbd_candidate":
                classifier.save_model(str(destination / "catboost_combined_rgbd_candidate.cbm"))

    rows=[]
    outputs=[]
    y=held.grasp_success.to_numpy(int)
    for name, probability in models.items():
        raw=np.split(probability,probability_cuts)
        versions = [("raw",raw[1],raw[2])]
        if name != "prior":
            platt=LogisticRegression().fit(probability_logit(raw[0]),calibrate.grasp_success)
            versions.append(("platt",*(platt.predict_proba(probability_logit(x))[:,1] for x in raw[1:])))
        for variant, dev, evaluated in versions:
            thresholds=np.unique(np.r_[.5,dev,np.nextafter(dev.max(),np.inf)])
            cutoff=max(thresholds,key=lambda p:balanced_accuracy_score(operating.grasp_success,dev>=p))
            y_hat=evaluated>=cutoff
            tn,fp,fn,tp=confusion_matrix(y,y_hat,labels=[0,1]).ravel()
            ece,_=reliability(y,evaluated)
            rows.append(dict(method=name,calibration=variant,fit=len(fit),calibrate=len(calibrate),
                             threshold_groups=len(operating),val=len(held),threshold=cutoff,
                             prevalence=y.mean(),ap=average_precision_score(y,evaluated),
                             auc=roc_auc_score(y,evaluated),brier=brier_score_loss(y,evaluated),ece=ece,
                             accuracy=accuracy_score(y,y_hat),precision=precision_score(y,y_hat,zero_division=0),
                             recall=recall_score(y,y_hat,zero_division=0),f1=f1_score(y,y_hat,zero_division=0),
                             balanced_accuracy=balanced_accuracy_score(y,y_hat),
                             macro_f1=f1_score(y,y_hat,average="macro"),tn=tn,fp=fp,fn=fn,tp=tp))
            outputs.append(held[["sample_id","group_id","grasp_success"]].assign(
                method=name,calibration=variant,score=evaluated,predicted=y_hat))
    summary=pd.DataFrame(rows)
    summary.to_csv(destination/"outcome_comparison.csv",index=False)
    summary.to_parquet(destination/"outcome_comparison.parquet",index=False)
    outcomes = pd.concat(outputs,ignore_index=True)
    outcomes.to_parquet(destination/"outcomes.parquet",index=False)
    if extended:
        metadata = pd.read_parquet(output / "manifest_rgbd_verified.parquet", columns=["sample_id", "product_class", "CR_code"])
        cohort = outcomes.merge(metadata, on="sample_id", validate="many_to_one")
        details = []
        for field in ("product_class", "CR_code"):
            for (method, calibration, value), group in cohort.groupby(["method", "calibration", field], dropna=False):
                truth = group.grasp_success
                pred = group.predicted
                tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
                details.append(dict(field=field, value=value, method=method, calibration=calibration,
                                    rows=len(group), positives=int(truth.sum()),
                                    ap=average_precision_score(truth, group.score) if truth.nunique() > 1 else np.nan,
                                    precision=precision_score(truth,pred,zero_division=0),
                                    recall=recall_score(truth,pred,zero_division=0),f1=f1_score(truth,pred,zero_division=0),
                                    tn=tn,fp=fp,fn=fn,tp=tp))
        by_cohort = pd.DataFrame(details)
        by_cohort.to_csv(destination / "cohort_metrics.csv", index=False)
        by_cohort.to_parquet(destination / "cohort_metrics.parquet", index=False)
    print(summary.sort_values("ap",ascending=False).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--extended", action="store_true")
    run(**vars(parser.parse_args()))
