"""Bounded, restartable phase-nine HPO over the selected phase-eight architectures."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
from time import monotonic, time

import numpy as np
import optuna
import pandas as pd
import torch


LIMITS = {"semantic": 20, "segmentation": 15, "point": 25, "region": 15, "axis": 15, "behavior": 10}
PILOTS = {"semantic": 6, "segmentation": 5, "point": 9, "region": 6, "axis": 6, "behavior": 6}
ORDER = ("point", "semantic", "region", "segmentation", "axis", "behavior")
TARGETS = {"semantic": "macro_f1", "segmentation": "mask_map", "point": "pck_50",
           "region": "iou", "axis": "mean", "behavior": "domain_macro_f1"}


def write_json(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Budget:
    def __init__(self, output):
        self.path = output / "budget.json"
        if self.path.is_file():
            self.data = json.loads(self.path.read_text())
        else:
            now = time()
            self.data = dict(start_utc=datetime.now(timezone.utc).isoformat(),
                             start_unix=now, deadline=now + 4 * 3600,
                             max_gpu_seconds=4 * 3600, trial_limits=LIMITS, pilot_trials=PILOTS)
            write_json(self.path, self.data)

    def check(self, reserve=0):
        if time() + reserve >= self.data["deadline"]:
            raise BudgetEnded("Four-hour wall-time bound for the GPU study")
        if shutil.disk_usage(self.path.parent).free < 50 * 2**30:
            raise BudgetEnded("Workspace is below the 50 GiB reserve")


class BudgetEnded(Exception):
    pass


def folds(groups, seed=9204):
    groups = np.asarray(groups, dtype=str)
    unique = np.unique(groups)
    np.random.default_rng(seed).shuffle(unique)
    confirmation = np.isin(groups, unique[:max(1, len(unique)//4)])
    if confirmation.all() or not confirmation.any():
        raise ValueError("Missing an independent confirmation partition")
    return ~confirmation, confirmation


def study_for(output, name):
    return optuna.create_study(study_name=name, storage=f"sqlite:///{output / 'study.sqlite3'}",
        load_if_exists=True, direction="minimize" if name == "axis" else "maximize",
        sampler=optuna.samplers.TPESampler(seed=9321 + list(LIMITS).index(name), n_startup_trials=3),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=0, n_min_trials=2))


def resources(func, directory):
    directory.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    try:
        return func()
    finally:
        write_json(directory / "resources.json", dict(gpu_job_seconds=monotonic() - started,
            torch_peak_mib=torch.cuda.max_memory_allocated()/2**20))
        gc.collect()
        torch.cuda.empty_cache()


def guarded(candidate, baseline, name):
    if name == "point":
        return (candidate["region_top1"] >= baseline["region_top1"] - .025
                and candidate["p95_px"] <= 1.05 * baseline["p95_px"]
                and candidate["coverage"] >= baseline["coverage"] - .01)
    if name == "axis":
        return candidate["p95"] <= baseline["p95"] + 2 and candidate["coverage"] >= baseline["coverage"] - .01
    if name == "behavior":
        return candidate["macro_f1"] >= baseline["macro_f1"] - .01 and candidate["normal_f1"] >= baseline["normal_f1"] - .01
    if name == "semantic":
        return candidate["zero_f1"] <= baseline["zero_f1"]
    return True


def gain(candidate, baseline, name):
    metric = TARGETS[name]
    return (candidate[metric] - baseline[metric]) * (-1 if name == "axis" else 1)


def run_study(base, output, budget, name):
    from aihub_suction_phase9_models import task

    work = output / name
    work.mkdir(exist_ok=True)
    lock = work / "selected.json"
    if lock.is_file():
        return
    adapter = task(name, base, work, budget)
    study = study_for(output, name)
    baseline = {}
    for split in ("screen", "confirm"):
        dest = work / f"frozen_{split}"
        saved = dest / "metrics.json"
        if saved.is_file():
            baseline[split] = json.loads(saved.read_text())
        else:
            budget.check(90)
            baseline[split] = resources(lambda: adapter.evaluate(adapter.reference, adapter.initial, split, dest), dest)
    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial(adapter.initial, user_attrs={"control": True}, skip_if_exists=True)

    def objective(trial):
        budget.check(600)
        params = adapter.suggest(trial)
        dest = work / f"trial_{trial.number:03}"
        before = [t.params for t in study.get_trials(deepcopy=False,
                  states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)) if t.number != trial.number]
        if trial.params in before:
            trial.set_user_attr("reason", "duplicate_parameter_values")
            raise optuna.TrialPruned("Duplicate parameters")
        checkpoint, metrics = resources(lambda: adapter.fit(params, 42, adapter.epochs, dest, trial), dest)
        trial.set_user_attr("checkpoint", str(checkpoint))
        trial.set_user_attr("guardrails", guarded(metrics, baseline["screen"], name))
        trial.set_user_attr("metrics", metrics)
        return metrics[TARGETS[name]]

    executed = sum(t.state != optuna.trial.TrialState.WAITING for t in study.trials)
    remaining = min(LIMITS[name], PILOTS[name]) - executed
    if remaining > 0:
        try:
            study.optimize(objective, n_trials=remaining, catch=(RuntimeError, ValueError))
        except BudgetEnded:
            pass
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    control = next((t for t in completed if t.user_attrs.get("control")), None)
    selected = dict(name=name, promoted=False, stage="frozen", checkpoint=str(adapter.reference),
                    baseline=baseline, counted_trials=len(study.trials), params=adapter.initial)
    candidates = [t for t in completed if not t.user_attrs.get("control") and t.user_attrs.get("guardrails")]
    candidates.sort(key=lambda t: t.value, reverse=name != "axis")
    if not control or not candidates:
        selected["reason"] = "no_qualified_candidate_or_control"
    else:
        top = candidates[0]
        selected.update(top_trial=top.number, control_trial=control.number,
                        best_screen=top.user_attrs["metrics"], control_screen=control.user_attrs["metrics"])
        margin = .30 if name == "axis" else .0025
        if min(gain(top.user_attrs["metrics"], other, name)
               for other in (baseline["screen"], control.user_attrs["metrics"])) < margin:
            selected["reason"] = "screening_gain_below_margin"
        else:
            confirmations = []
            chosen_params = {**adapter.initial, **top.params}
            try:
                for seed in (43, 44):
                    budget.check(720)
                    dest = work / f"confirm_{seed}"
                    saved = dest / "locked.json"
                    if saved.is_file():
                        check = json.loads(saved.read_text())
                    else:
                        checkpoint, _ = resources(lambda: adapter.fit(chosen_params, seed, adapter.epochs+1,
                                                                       dest, None), dest)
                        metrics = resources(lambda: adapter.evaluate(checkpoint, chosen_params, "confirm", dest/"audit"),
                                            dest/"audit")
                        check = dict(seed=seed, checkpoint=str(checkpoint), metrics=metrics)
                        write_json(saved, check)
                    confirmations.append(check)
            except BudgetEnded:
                selected["reason"] = "confirmation_budget_exhausted"
            selected["confirmations"] = confirmations
            if len(confirmations) == 2:
                qualifies = [guarded(run["metrics"], baseline["confirm"], name) and
                             gain(run["metrics"], baseline["confirm"], name) >= margin for run in confirmations]
                if all(qualifies):
                    selected.update(promoted=True, stage="validation_selected", reason="both_confirmation_seeds",
                                    checkpoint=confirmations[0]["checkpoint"], params=chosen_params)
                else:
                    selected["reason"] = "confirmation_margin_or_guardrail"
    write_json(lock, selected)
    print(name, selected["reason"], flush=True)


def main(base, output, mode, only=None):
    output.mkdir(parents=True, exist_ok=True)
    budget = Budget(output)
    if not torch.cuda.is_available():
        raise RuntimeError("Phase nine requires the existing CUDA runtime")
    torch.set_num_threads(3)
    if mode == "hpo":
        for name in ([only] if only else ORDER):
            try:
                budget.check(900)
                run_study(base, output, budget, name)
            except BudgetEnded as exc:
                print(str(exc), flush=True)
                break
    else:
        from aihub_suction_phase9_release import release
        release(base, output, budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("hpo", "release"), required=True)
    parser.add_argument("--only", choices=ORDER)
    main(**vars(parser.parse_args()))
