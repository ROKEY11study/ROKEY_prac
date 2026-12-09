"""Offline episode-level test of adding candidate product context to joint transitions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch.utils.data import DataLoader

from aihub_state_pairs import JOINTS
from aihub_suction_data import ProductRGBDDataset
from aihub_suction_manifest import group, logical


def scale_visual_weight(features, weight):
    transformed = features.copy()
    transformed[:, 6:] *= weight * np.sqrt(6 / (features.shape[1] - 6))
    return transformed


def run(data,results,out,weighted_knn=False,manifest=None):
    base = out
    if manifest is not None:
        out = base / "goal_verified_replay"
        out.mkdir(exist_ok=True)
    frames=pd.read_parquet(manifest or base/"manifest.parquet")
    product=frames.loc[frames.modality.eq("product")&frames.research_split.isin(["train","val"])]
    product=product.drop_duplicates("group_id",keep=False)
    pairs=pd.read_parquet(results/"extension/pairs/pairs.parquet").query("role in ['train','val']").copy()
    pairs["group_id"]=pairs.video_id.map(logical).map(group)
    eligible=pairs.merge(product,left_on=["group_id","role"],right_on=["group_id","research_split"],validate="many_to_one")
    geometry=pd.read_parquet(base/"geometry_labels.parquet",columns=["sample_id","u","v"])
    eligible=eligible.merge(geometry,on="sample_id",validate="many_to_one")
    eligible=eligible.replace([np.inf,-np.inf],np.nan).dropna(subset=["u","v"])
    train=eligible.loc[eligible.role.eq("train")].sample(frac=1,random_state=42).drop_duplicates("group_id").head(2400)
    val=eligible.loc[eligible.role.eq("val")].drop_duplicates("group_id")
    if set(train.group_id)&set(val.group_id):
        raise ValueError("Work-group overlap")
    records={}
    for name,chunk in (("train",train),("val",val)):
        ds=ProductRGBDDataset(data,chunk,name,size=64)
        dl=DataLoader(ds,batch_size=64,num_workers=4,prefetch_factor=2,persistent_workers=True)
        reps=[]
        for batch in dl:
            rgb=batch["rgb"].numpy().astype(np.float32)/255
            depth=batch["depth"].numpy().astype(np.float32)
            mass=(depth>0).mean((1,2))
            tile=rgb.reshape(-1,4,16,4,16,3).mean((2,4))
            depth=np.where(depth>0,depth,np.nan)
            tiles=np.nan_to_num(np.nanmedian(depth.reshape(-1,4,16,4,16),axis=(2,4)))
            reps.append(np.c_[tile.reshape(-1,48),tiles.reshape(-1,16),mass])
        visual=np.concatenate(reps)
        q=chunk[[f"{k}_t" for k in JOINTS]].to_numpy(np.float32)
        delta=chunk[[f"delta_{k}" for k in JOINTS]].to_numpy(np.float32)
        point=chunk[["u","v"]].to_numpy(np.float32)
        records[name]=(q,visual,point,delta)
    q,z,p,y=records["train"]
    v,x,w,t=records["val"]
    if weighted_knn:
        rows = []
        for name, train_visual, val_visual in (("rgb", z[:, :48], x[:, :48]), ("rgbd", z, x)):
            estimator = GridSearchCV(
                make_pipeline(StandardScaler(), FunctionTransformer(scale_visual_weight),
                              KNeighborsRegressor(weights="distance")),
                {"functiontransformer__kw_args": [{"weight": weight} for weight in (0., .1, .3, 1., 3.)],
                 "kneighborsregressor__n_neighbors": [3, 7, 15, 31]},
                cv=GroupKFold(3), scoring="neg_mean_squared_error",
            )
            estimator.fit(np.c_[q, train_visual], y, groups=train.group_id)
            error = estimator.predict(np.c_[v, val_visual]) - t
            table = pd.DataFrame(estimator.cv_results_)[["params", "mean_test_score"]].copy()
            table["mode"] = name
            table["weight"] = table.params.map(lambda p: p["functiontransformer__kw_args"]["weight"])
            table["neighbors"] = table.params.map(lambda p: p["kneighborsregressor__n_neighbors"])
            table.drop(columns="params").to_csv(out / f"offline_goal_weighted_knn_{name}_cv.csv", index=False)
            rows.append(dict(mode=name, weight=estimator.best_params_["functiontransformer__kw_args"]["weight"],
                             neighbors=estimator.best_params_["kneighborsregressor__n_neighbors"],
                             groups=len(t), rmse=np.sqrt(np.square(error).mean()),
                             mae=np.abs(error).mean()))
        table = pd.DataFrame(rows)
        table.to_csv(out / "offline_goal_weighted_knn.csv", index=False)
        table.to_parquet(out / "offline_goal_weighted_knn.parquet", index=False)
        print(table.to_string(index=False), flush=True)
        return
    rows=[]
    errors=[]
    for name,a,b in (("joint",q,v),("joint_rgb",np.c_[q,z[:,:48]],np.c_[v,x[:,:48]]),
                     ("joint_rgbd",np.c_[q,z],np.c_[v,x]),
                     ("joint_rgbd_logged_2d_oracle",np.c_[q,z,p],np.c_[v,x,w])):
        sc=StandardScaler().fit(a)
        features=sc.transform(a)
        query=sc.transform(b)
        for label,est in (("ridge",Ridge(alpha=4.)),("rf",RandomForestRegressor(
            n_estimators=64,max_depth=16,min_samples_leaf=3,n_jobs=4,random_state=42))):
            est.fit(features,y)
            pred=est.predict(query)
            error=pred-t
            errors.append(pd.DataFrame(dict(group_id=val.group_id.to_numpy(),mode=name,model=label,
                                            mse=np.square(error).mean(axis=1))))
            rows.append(dict(mode=name,model=label,train=len(y),val=len(t),
                             rmse=np.sqrt(np.square(error).mean()),mae=np.abs(error).mean(),
                             alignment="offline_candidate_group_unverified_time"))
        knn = GridSearchCV(
            make_pipeline(StandardScaler(), KNeighborsRegressor(weights="distance")),
            {"kneighborsregressor__n_neighbors": [3, 7, 15, 31]},
            cv=GroupKFold(3), scoring="neg_mean_squared_error",
        )
        knn.fit(a, y, groups=train.group_id)
        error = knn.predict(b) - t
        errors.append(pd.DataFrame(dict(group_id=val.group_id.to_numpy(), mode=name, model="knn",
                                        mse=np.square(error).mean(axis=1))))
        rows.append(dict(mode=name, model="knn", train=len(y), val=len(t),
                         rmse=np.sqrt(np.square(error).mean()), mae=np.abs(error).mean(),
                         neighbors=knn.best_params_["kneighborsregressor__n_neighbors"],
                         alignment="offline_candidate_group_unverified_time"))
    pd.concat(errors, ignore_index=True).to_parquet(out / "offline_goal_group_errors.parquet", index=False)
    df=pd.DataFrame(rows)
    df.to_csv(out/"offline_goal_probe.csv",index=False)
    df.to_parquet(out/"offline_goal_probe.parquet",index=False)
    print(df.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("data","results","out"):
        p.add_argument(field,type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--weighted-knn",action="store_true")
    run(**vars(p.parse_args()))
