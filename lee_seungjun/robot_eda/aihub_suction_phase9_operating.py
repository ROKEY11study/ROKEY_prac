"""Select inference operating points on the development data after checkpoint selection."""
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from aihub_suction_phase8_product_selection import match_all, report
from aihub_suction_phase9 import gain, guarded, write_json, resources
from aihub_suction_phase9_models import task
from aihub_suction_phase9_yolo import predict_boxes


def tune(name, base, output, budget, model_selection):
    store = output/"operating"/name
    store.mkdir(parents=True,exist_ok=True)
    lock=store/"selected.json"
    if lock.is_file():
        import json
        return json.loads(lock.read_text())
    adapter=task(name,base,store,budget)
    checkpoint=Path(model_selection["checkpoint"])
    current=model_selection["params"]
    if name == "point":
        original=dict(top_k=5,peak=0.,separation=1)
    elif name == "region":
        original=dict(threshold=.5)
    else:
        original=dict(confidence=.25,nms=.7)
    cache={}
    def evaluate(params, split):
        budget.check(30)
        if name == "semantic":
            key=(split,params["nms"])
            if key not in cache:
                cohort=adapter.rows[split]
                pred=predict_boxes(checkpoint,cohort,adapter.images,budget,nms=params["nms"])
                cache[key]=match_all(cohort,pred,adapter.names)
            detail,stats=report(adapter.names,cache[key],params["confidence"])
            stats["lowest10"]=float(detail.nsmallest(10,"f1").f1.mean())
            return stats
        with_tables=adapter.make_prediction(*adapter.load(checkpoint),{**current,**params},split)
        return with_tables[0]
    sqlite=f"sqlite:///{output/'study.sqlite3'}"
    study=optuna.create_study(study_name=f"{name}_operating",storage=sqlite,load_if_exists=True,
        direction="maximize",sampler=optuna.samplers.TPESampler(seed=1293,n_startup_trials=3))
    for trial in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number,state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial(original,skip_if_exists=True)
    reference={split:resources(lambda:evaluate(original,split),store/f"frozen_{split}") for split in ("screen","confirm")}
    def objective(trial):
        if name=="semantic":
            params=dict(confidence=trial.suggest_float("confidence",.10,.60,step=.025),
                        nms=trial.suggest_categorical("nms",[.4,.55,.7]))
        elif name=="point":
            params=dict(top_k=trial.suggest_categorical("top_k",[3,5]),
                        peak=trial.suggest_categorical("peak",[0.,.10,.25]),
                        separation=trial.suggest_categorical("separation",[1,2,3]))
        else:
            params=dict(threshold=trial.suggest_float("threshold",.25,.70,step=.05))
        if params in [t.params for t in study.get_trials(deepcopy=False,
                     states=(optuna.trial.TrialState.COMPLETE,))]:
            raise optuna.TrialPruned("Duplicate operating point")
        metrics=resources(lambda:evaluate(params,"screen"),store/f"trial_{trial.number:03d}")
        trial.set_user_attr("metrics",metrics)
        safe=guarded(metrics,reference["screen"],name)
        if name == "point":
            safe &= metrics["region_top5"] >= reference["screen"]["region_top5"] - .01
        trial.set_user_attr("safe",bool(safe))
        return metrics[{"semantic":"macro_f1","point":"region_top5","region":"iou"}[name]]
    executed=sum(t.state != optuna.trial.TrialState.WAITING for t in study.trials)
    remain={"semantic":7,"point":7,"region":6}[name]-executed
    if remain>0:
        study.optimize(objective,n_trials=remain)
    completed=sorted((t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE and t.user_attrs["safe"]),
                     key=lambda t:t.value,reverse=True)
    selected=dict(parameters=original,promoted=False,reference=reference,reason="no_validation_operating_gain",
                  trials=len(study.trials))
    if completed:
        candidate=completed[0]
        selected.update(candidate=candidate.params,screen=candidate.user_attrs["metrics"])
        if candidate.params!=original:
            confirm=resources(lambda:evaluate(candidate.params,"confirm"),store/"candidate_confirm")
            selected["confirmation"]=confirm
            margin=.0025
            if name=="point":
                improvement=confirm["region_top5"]-reference["confirm"]["region_top5"]
                screen_gain=selected["screen"]["region_top5"]-reference["screen"]["region_top5"]
                safe = confirm["pck_50"] >= reference["confirm"]["pck_50"] - .005
            else:
                improvement=gain(confirm,reference["confirm"],name)
                screen_gain=gain(selected["screen"],reference["screen"],name)
                safe = True
            if min(improvement,screen_gain)>=margin and safe and guarded(confirm,reference["confirm"],name):
                selected.update(parameters=candidate.params,promoted=True, reason="confirmation_gain")
    write_json(lock,selected)
    return selected
