"""Evaluate outcome models at the logged suction point with held-group calibration."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def probability_logit(probability):
    p=np.clip(probability,1e-6,1-1e-6)
    return np.log(p/(1-p))[:,None]


def reliability(y,p):
    bins=np.minimum(np.floor(p*10).astype(int),9)
    table=pd.DataFrame(dict(bin=bins,label=y,probability=p)).groupby("bin").agg(
        samples=("label","size"),observed=("label","mean"),predicted=("probability","mean")).reset_index()
    error=np.average(np.abs(table.observed-table.predicted),weights=table.samples)
    return float(error),table


def run(output):
    samples=pd.read_parquet(output/"surface_features.parquet").query("radius == 23").reset_index(drop=True)
    metadata=pd.read_parquet(output/"manifest_linked.parquet",columns=["sample_id","product_class","CR_code"])
    samples=samples.merge(metadata,on="sample_id",validate="one_to_one")
    development=samples.loc[samples.role.eq("train")].reset_index(drop=True)
    test=samples.loc[samples.role.eq("val")].reset_index(drop=True)
    fitting,calibration,threshold=[development.iloc[i] for i in training_partition(development)]
    group_sets=[set(x.group_id) for x in (fitting,calibration,threshold,test)]
    if any(a&b for i,a in enumerate(group_sets) for b in group_sets[i+1:]):
        raise ValueError("Overlap between model fit, calibration, threshold selection or evaluation")
    fields=["residual_raw","curvature","neighbors","valid_fraction"]
    models={
        "majority_prior":(None,fields),
        "logistic_surface":(make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)),fields),
        "forest_surface":(RandomForestClassifier(n_estimators=96,min_samples_leaf=12,n_jobs=3,random_state=42),fields),
        "logistic_surface_and_direction_oracle":(make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)),
                                                  fields+["cosine_inverse"]),
    }
    y=test.success.to_numpy(int)
    cohort=[]
    result=[]
    curves=[]
    reliability_rows=[]
    categories=[]
    for name,(model,keys) in models.items():
        if model is None:
            raw=[np.full(len(x),fitting.success.mean()) for x in (calibration,threshold,test)]
            versions=[("prior",raw[1],raw[2])]
        else:
            model.fit(fitting[keys],fitting.success)
            raw=[model.predict_proba(x[keys])[:,1] for x in (calibration,threshold,test)]
            platt=LogisticRegression().fit(probability_logit(raw[0]),calibration.success)
            versions=[("raw",raw[1],raw[2]),("platt",*(platt.predict_proba(probability_logit(v))[:,1] for v in raw[1:]))]
        for variant,on_threshold,evaluation in versions:
            cuts=np.unique(np.r_[.5,on_threshold,np.nextafter(on_threshold.max(),np.inf)])
            cut=max(cuts,key=lambda t:balanced_accuracy_score(threshold.success,on_threshold>=t))
            classified=(evaluation>=cut).astype(int)
            precision,recall,f1,_=precision_recall_fscore_support(y,classified,average="binary",zero_division=0)
            tn,fp,fn,tp=confusion_matrix(y,classified,labels=[0,1]).ravel()
            ece,bins=reliability(y,evaluation)
            descriptor=dict(method=name,calibration=variant)
            result.append(dict(**descriptor,fit_rows=len(fitting),calibration_rows=len(calibration),threshold_rows=len(threshold),
                               validation_rows=len(y),prevalence=y.mean(),threshold=cut,
                               ap=average_precision_score(y,evaluation),auc=roc_auc_score(y,evaluation),
                               accuracy=accuracy_score(y,classified),balanced_accuracy=balanced_accuracy_score(y,classified),
                               precision=precision,recall=recall,f1=f1,macro_f1=f1_score(y,classified,average="macro"),
                               brier=brier_score_loss(y,evaluation),ece=ece,tn=tn,fp=fp,fn=fn,tp=tp))
            cohort.append(test[["sample_id","group_id","product_class","CR_code","success"]].assign(
                **descriptor,score=evaluation,prediction=classified,threshold=cut))
            px,rx,_=precision_recall_curve(y,evaluation)
            x,z,_=roc_curve(y,evaluation)
            curves.extend([pd.DataFrame(dict(x=rx,y=px,curve="pr",**descriptor)),
                           pd.DataFrame(dict(x=x,y=z,curve="roc",**descriptor))])
            reliability_rows.append(bins.assign(**descriptor))
            for axis in ("product_class","CR_code"):
                for level,subset in test.groupby(axis):
                    ids=subset.index.to_numpy()
                    if len(ids)<5:
                        continue
                    p,r,f,_=precision_recall_fscore_support(y[ids],classified[ids],average="binary",zero_division=0)
                    categories.append(dict(**descriptor,axis=axis,level=level,rows=len(ids),positive=int(y[ids].sum()),
                                           precision=p,recall=r,f1=f))
    metric=pd.DataFrame(result)
    metric.to_csv(output/"outcome_calibration.csv",index=False)
    metric.to_parquet(output/"outcome_calibration.parquet",index=False)
    pd.DataFrame(categories).to_csv(output/"outcome_calibration_cohorts.csv",index=False)
    pd.concat(curves,ignore_index=True).to_parquet(output/"outcome_calibration_curves.parquet",index=False)
    pd.concat(cohort,ignore_index=True).to_parquet(output/"outcome_calibration_predictions.parquet",index=False)
    pd.concat(reliability_rows,ignore_index=True).to_csv(output/"outcome_reliability.csv",index=False)
    print(metric[["method","calibration","ap","balanced_accuracy","brier","ece"]].to_string(index=False))


def training_partition(frame):
    pool,threshold=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=72).split(frame,groups=frame.group_id))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=73).split(pool,groups=frame.group_id.iloc[pool]))
    return pool[a],pool[b],threshold


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
