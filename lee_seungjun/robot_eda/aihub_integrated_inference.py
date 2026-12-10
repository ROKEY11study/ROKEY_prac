"""Run the existing robot perception and next-state checkpoints together."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from aihub_state_pairs import JOINTS

import _runtime_compat  # Add sibling packages for historical script invocations.
from runtime.inference.robot import RobotInference


def evaluate(results, weights, output, size):
    base=results/"extension/full_data"
    frame=pd.read_parquet(base/"frames.parquet").set_index("frame_id")
    pairs=pd.read_parquet(results/"extension/pairs/pairs.parquet").query("role == 'val'").set_index("frame_id_t")
    val=frame.query("role == 'val'")
    rare=val.index[val.behavior.eq("상품 이송 실패")]
    ordinary=val.index[~val.index.isin(rare)]
    rng=np.random.default_rng(42)
    sample=val.loc[list(rng.choice(ordinary,min(size,len(ordinary)),replace=False))+list(rare)]
    ids=sample.index.union(pairs.index)
    cohort=val.loc[ids]
    joint=cohort[JOINTS].to_numpy(np.float32)
    timings=[]
    rows=[]
    for separate in (False,True):
        system=RobotInference(results,weights,separate)
        paths=[base/"images/val"/f"{idx}.jpg" for idx in ids]
        system.infer(paths[:1],joint[:1])
        parts=[]
        started=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i in range(0,len(paths),16):
            parts.append(system.infer(paths[i:i+16],joint[i:i+16]))
        elapsed=perf_counter()-started
        timing=dict(separate_detector=separate,frames=len(ids),seconds=elapsed,
                    ms_frame=1000*elapsed/len(ids),peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)
        timings.append(timing)
        pose=np.concatenate([p[0] for p in parts])
        detected=np.concatenate([p[3] for p in parts])
        positions=ids.get_indexer(sample.index)
        pi=ids.get_indexer(pairs.index)
        target=pairs[[f"delta_{j}" for j in JOINTS]].to_numpy()
        truth=sample.behavior.to_numpy()
        truth_fail=truth=="상품 이송 실패"
        for mode in ("measured","estimated","rgb"):
            if mode=="rgb":
                scores=np.concatenate([p[1] for p in parts])
                delta=None
            else:
                scores=np.concatenate([p[2][mode][0] for p in parts])
                delta=np.concatenate([p[2][mode][1] for p in parts])
            test=scores[positions]
            failure=test[:,system.classes.index("상품 이송 실패")]
            precision,recall,cut=precision_recall_curve(truth_fail,failure)
            eligible=np.flatnonzero((precision[:-1]>=.35)&(recall[:-1]>0))
            idx=eligible[np.argmax(recall[eligible])] if len(eligible) else None
            rows.append(dict(separate_detector=separate,mode=mode,classification_rows=len(sample),
                             failure_positives=int(truth_fail.sum()),macro_f1=f1_score(truth,np.asarray(system.classes)[test.argmax(1)],average="macro"),
                             pilot_failure_ap=average_precision_score(truth_fail,failure),
                             pilot_failure_threshold=None if idx is None else cut[idx],
                             pilot_failure_precision=0 if idx is None else precision[idx],
                             pilot_failure_recall=0 if idx is None else recall[idx],
                             roi_found=detected.mean(),pose_mae=np.abs(pose-joint).mean(),
                             j6_mae=np.abs(pose[:,5]-joint[:,5]).mean(),
                             pair_rows=len(pairs),delta_rmse=None if delta is None else np.sqrt(np.square(delta[pi]-target).mean())))
        del system,parts
        torch.cuda.empty_cache()
    output.mkdir(parents=True,exist_ok=True)
    for name,data in (("comparison",rows),("timings",timings)):
        table=pd.DataFrame(data)
        table.to_csv(output/f"{name}.csv",index=False)
        table.to_parquet(output/f"{name}.parquet",index=False)
        print(table.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("/workspace/results/aihub_vision"))
    parser.add_argument("--weights",type=Path,default=Path("/workspace/models/aihub_vision"))
    sub=parser.add_subparsers(dest="command",required=True)
    predict=sub.add_parser("predict")
    predict.add_argument("image",type=Path)
    predict.add_argument("--joints",type=float,nargs=6)
    predict.add_argument("--separate-detector",action="store_true")
    pilot=sub.add_parser("evaluate")
    pilot.add_argument("output",type=Path)
    pilot.add_argument("--samples",type=int,default=512)
    args=parser.parse_args()
    if args.command=="predict":
        result=RobotInference(args.results,args.weights,args.separate_detector).predict(args.image.resolve(),args.joints)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    else:
        evaluate(args.results,args.weights,args.output,args.samples)
