"""Export measured phase-nine studies, static figures, and a cached-results notebook."""
import gc
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient
import numpy as np
import optuna
import pandas as pd

from aihub_suction_phase9 import LIMITS, TARGETS, write_json


def save_table(table, path):
    table.to_csv(path.with_suffix(".csv"),index=False)
    table.to_parquet(path.with_suffix(".parquet"),index=False)


def export(output):
    sqlite=f"sqlite:///{output/'study.sqlite3'}"
    experiments=optuna.get_all_study_summaries(storage=sqlite)
    runs,curves=[],[]
    for meta in experiments:
        name=meta.study_name
        root=output/"operating"/name.removesuffix("_operating") if name.endswith("_operating") else output/name
        study=optuna.load_study(study_name=name,storage=sqlite)
        for t in study.trials:
            dest=root/f"trial_{t.number:03}"
            resource=dest/"resources.json"
            measures=json.loads(resource.read_text()) if resource.is_file() else {}
            reason=t.user_attrs.get("reason")
            if t.state==optuna.trial.TrialState.PRUNED and not reason:
                reason="median_pruner" if resource.is_file() else "duplicate_parameter_values"
            runs.append(dict(study=name,trial=t.number,state=t.state.name,value=t.value,
                duration_seconds=t.duration.total_seconds() if t.duration else np.nan,
                parameters=json.dumps(t.params,ensure_ascii=False),metrics=json.dumps(t.user_attrs.get("metrics",{}),ensure_ascii=False),
                intermediate_values=json.dumps(t.intermediate_values),
                control=t.user_attrs.get("control",False), reason=reason,**measures))
        for path in sorted(root.glob("*/learning_curve.csv")):
            values=pd.read_csv(path)
            values.insert(0,"run",path.parent.name)
            values.insert(0,"study",name)
            curves.append(values)
    trials=pd.DataFrame(runs)
    if not trials.empty:
        training=trials.study.str.replace("_operating","",regex=False)
        assert len(trials)<=100 and all((training==k).sum()<=v for k,v in LIMITS.items())
        save_table(trials,output/"trials")
        summary=trials.groupby(["study","state"],dropna=False).size().rename("count").reset_index()
        save_table(summary,output/"trial_states")
    if curves:
        save_table(pd.concat(curves,ignore_index=True),output/"learning_curves")
    measured=[]
    for path in output.rglob("resources.json"):
        record=json.loads(path.read_text())
        measured.append(dict(path=str(path.parent.relative_to(output)),**record))
    if measured:
        save_table(pd.DataFrame(measured),output/"gpu_jobs")
    if (output/"inference_benchmark.csv").is_file():
        latency=pd.read_csv(output/"inference_benchmark.csv")
        stats=pd.read_csv(output/"final_evaluation/summary.csv")
        product_quality=dict(zip(stats.query("task=='semantic'").model,stats.query("task=='semantic'").macro_f1))
        latency["semantic_macro_f1"]=latency.system.map(product_quality)
        latency["pareto"]=True
        for _, indexes in latency.groupby("mode").groups.items():
            for row in indexes:
                r=latency.loc[row]
                dominates=(latency.loc[indexes,"p50_ms"]<=r.p50_ms)&(
                    latency.loc[indexes,"peak_allocated_mib"]<=r.peak_allocated_mib)&(
                    latency.loc[indexes,"semantic_macro_f1"]>=r.semantic_macro_f1)
                better=(latency.loc[indexes,"p50_ms"]<r.p50_ms)|(
                    latency.loc[indexes,"peak_allocated_mib"]<r.peak_allocated_mib)|(
                    latency.loc[indexes,"semantic_macro_f1"]>r.semantic_macro_f1)
                latency.loc[row,"pareto"]=not (dominates&better).any()
        save_table(latency,output/"pareto")


def make_figures(output):
    folder=output/"figures"
    folder.mkdir(exist_ok=True)
    if not (output/"trials.csv").is_file():
        return
    trials=pd.read_csv(output/"trials.csv")
    train=trials.loc[~trials.study.str.endswith("_operating")]
    fig,grid=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for (name,t),ax in zip(train.groupby("study",sort=False),grid.flat):
        for state,part in t.groupby("state"):
            ax.plot(part.trial,part.value,linestyle="none",marker="o" if state=="COMPLETE" else "x",label=state)
        ax.set(title=name,xlabel="Trial",ylabel=TARGETS[name])
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(folder/"optimization_history.png",dpi=150)
    plt.close(fig)
    sqlite=f"sqlite:///{output/'study.sqlite3'}"
    core=optuna.load_study(study_name="point",storage=sqlite)
    if len([r for r in core.trials if r.state==optuna.trial.TrialState.COMPLETE])>=3:
        from optuna.visualization import matplotlib as ov
        params=["lr","wd","sigma","padding","coordinate"]
        for label,fn in (("importance",ov.plot_param_importances),("parallel",ov.plot_parallel_coordinate),("slice",ov.plot_slice)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ax=fn(core,params=params)
                    fig=np.asarray(ax,dtype=object).flat[0].figure
                    fig.savefig(folder/f"{label}.png",dpi=140,bbox_inches="tight")
                    plt.close(fig)
                except (ValueError,RuntimeError) as error:
                    print(f"Figure {label}: {error}",flush=True)
                    plt.close("all")
    if (output/"learning_curves.csv").is_file():
        curves=pd.read_csv(output/"learning_curves.csv")
        fig,grid=plt.subplots(2,3,figsize=(13,7),layout="constrained")
        for (name,values),ax in zip(curves.groupby("study",sort=False),grid.flat):
            for run,d in values.groupby("run"):
                ax.plot(d.epoch,d[TARGETS[name]],marker=".",label=run)
            ax.set(title=name,xlabel="Epoch",ylabel=TARGETS[name])
            ax.legend(fontsize=6,ncol=2)
        fig.savefig(folder/"learning_curves.png",dpi=150)
        plt.close(fig)
    finals=output/"final_evaluation"
    if not (finals/"summary.csv").is_file():
        return
    cm=pd.read_csv(finals/"semantic_phase9_confusion.csv",index_col=0)
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(np.log1p(cm.to_numpy()),aspect="equal",interpolation="nearest",cmap="magma")
    fig.colorbar(im,ax=ax,label="log(1 + count)")
    ax.set(title="Product detection confusion",xlabel="Predicted class (ID order)",ylabel="Observed class (ID order)")
    fig.savefig(folder/"product_confusion.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    a=pd.read_csv(finals/"semantic_phase8_per_product.csv")
    b=pd.read_csv(finals/"semantic_phase9_per_product.csv")
    result=a.merge(b,on="product",suffixes=("_8","_9"))
    fig,ax=plt.subplots(figsize=(7,6))
    ax.scatter(result.f1_8,result.f1_9,s=12,alpha=.65)
    ax.plot([0,1],[0,1],color=".5")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Phase 8 F1",ylabel="Phase 9 F1",title="198 products on the fixed Holdout")
    fig.savefig(folder/"product_f1.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    if (finals/"behavior_final_classes.csv").is_file():
        b=pd.read_csv(finals/"behavior_final_classes.csv")
        if {"behavior","mode","f1"}<=set(b.columns):
            fig,ax=plt.subplots(figsize=(10,5))
            names={"상품 이송":"Transfer","상품 이송 실패":"Transfer failure","상품 파지":"Grasp",
                   "상품 하역":"Unload","이송 위치로 이동":"Move to transfer","파지 실패":"Grasp failure"}
            b["behavior"]=b.behavior.replace(names)
            b.pivot(index="behavior",columns="mode",values="f1").plot.bar(ax=ax,rot=25)
            ax.set(xlabel="",ylabel="F1")
            fig.savefig(folder/"behavior_f1.png",dpi=150,bbox_inches="tight")
            plt.close(fig)
    before=pd.read_parquet(output.parent/"suction_phase8/grasp_selection/holdout_details.parquet")
    pred=finals/"grasp_replay/grasp_selection/holdout_details.parquet"
    after=pd.read_parquet(pred) if pred.is_file() else before
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for key,axis,units in zip(("point_error_px","pointnet_degrees"),axes,("pixels","degrees")):
        for name,part in (("Phase 8",before),("Phase 9",after)):
            v=np.sort(part[key].dropna())
            axis.step(v,np.arange(1,len(v)+1)/len(v),where="post",label=name)
        axis.set(xlabel=f"Absolute error ({units})",ylabel="Cumulative proportion")
        axis.legend()
    fig.savefig(folder/"grasp_errors.png",dpi=150)
    plt.close(fig)
    path=output/"pareto.csv"
    if path.is_file():
        table=pd.read_csv(path)
        fig,ax=plt.subplots(figsize=(7,5))
        for name,group in table.groupby("mode"):
            ax.scatter(group.p50_ms,group.semantic_macro_f1,label=name,s=65)
            for row in group.itertuples():
                ax.annotate(f"{row.system} ({row.peak_allocated_mib:.0f} MiB)",
                    (row.p50_ms,row.semantic_macro_f1),xytext=(3,6),textcoords="offset points",fontsize=8)
        ax.set(xlabel="Batch 1 p50 (ms)",ylabel="Product Macro F1",title="Performance and inference cost")
        ax.set_ylim(max(0,table.semantic_macro_f1.min()-.04),min(1,max(.90,table.semantic_macro_f1.max()+.02)))
        ax.legend()
        fig.savefig(folder/"pareto.png",dpi=150,bbox_inches="tight")
        plt.close(fig)
    gc.collect()


def render(output):
    make_figures(output)
    notebook=nbformat.v4.new_notebook()
    code=nbformat.v4.new_code_cell
    notebook.cells=[nbformat.v4.new_markdown_cell("# AI Hub 9차 최종 HPO\n\n고정 산출물을 읽어 학습과 평가 결과를 재현한다."),
        code(f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
root=Path({str(output)!r})
'''),
        code("""for relative in ("trial_states.csv","final_evaluation/summary.csv","final_evaluation/bootstrap.csv","inference_benchmark.csv","pareto.csv"):
    path=root/relative
    if path.exists():
        print(relative)
        values=pd.read_csv(path).dropna(axis=1,how="all")
        display(values)
"""),
        code("""for relative in ("decisions.json","best_hyperparameters.json"):
    path=root/relative
    if path.exists():
        content=json.loads(path.read_text())
        display(pd.DataFrame([{**{"task": key}, **{k:v for k,v in value.items() if k in ["promoted","reason","changed","checkpoint","params"]}} for key,value in content.items()]))
"""),
        code("""for path in sorted((root/"figures").glob("*.png")):
    print(path.stem)
    display(Image(filename=str(path)))
""")]
    path=output/"suction_phase9.ipynb"
    if path.is_file():
        return
    executed=NotebookClient(notebook,timeout=120,kernel_name="python3").execute()
    nbformat.write(executed,path)
    write_json(output/"complete.json",dict(notebook=str(path),scored=(output/"final_evaluation/summary.csv").is_file()))
