"""Bundle all Phase 6 tables and execute the research notebook."""
import argparse
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient


def run(root):
    paths=["baseline/behavior","baseline/pose_joints","baseline/propagation","baseline/retrieval","baseline/vision",
           "live/live","live/latency","oof/forecasts","oof/uncertainty","shared/shared","shared/gradients",
           "retrieval/retrieval","retrieval/knn_forecast","retrieval/domain_probes",
           "deploy/updated_forecast","deploy/paired_gain","deploy/future_failure","deploy/deployed_uncertainty",
           "benchmark/benchmark","export/export","balancing/balancing"]
    tables={key:pd.read_parquet(root/f"{key}.parquet") for key in paths}
    results=pd.concat([table.assign(section=key) for key,table in tables.items()],ignore_index=True)
    results.to_csv(root/"all_results.csv",index=False)
    results.to_parquet(root/"all_results.parquet",index=False)
    shared=tables["shared/shared"].query("sensor == 'camera'").groupby("mode")[["macro_f1","pose_mae","delta_rmse"]].mean()
    live=tables["live/live"].set_index("mode")
    timing=tables["benchmark/benchmark"].query("batch == 1").set_index("mode")
    original=live.loc["estimated",["macro_f1","pose_mae","delta_rmse"]].astype(float)
    adapted=original.copy()
    adapted["delta_rmse"]=tables["deploy/updated_forecast"].set_index("mode").loc["camera_adapted_live","rmse"]
    measured=live.loc["measured",["macro_f1","pose_mae","delta_rmse"]].astype(float)
    pareto=pd.DataFrame([original,adapted,shared.loc["kd_dropout"],measured],
                         index=["modular_camera","oof_adapted_camera","shared_kd_camera","modular_measured"])
    pareto["p50_ms"]=[timing.loc[name,"p50_ms"] for name in ("modular_single_decode","phase6_full_api",
                                                            "shared_kd_core","modular_single_decode")]
    pareto["sensor"]=["camera","camera","camera","measured"]
    points=pareto.iloc[:3][["macro_f1","pose_mae","delta_rmse","p50_ms"]].to_numpy()
    points[:,0]*=-1
    frontier=[not np.any((points<=x).all(1)&(points<x).any(1)) for x in points]
    pareto["camera_nondominated_descriptive"]=frontier+[None]
    pareto.rename_axis("mode").reset_index().to_csv(root/"pareto.csv",index=False)
    nb=nbformat.v4.new_notebook()
    cell=nbformat.v4.new_code_cell
    nb.cells=[
        nbformat.v4.new_markdown_cell("# AI Hub 71713 · 6차 통합 최적화\n\n자연 분포 Validation, 영상 그룹 OOF, 현 시점 입력과 이후 관측점 정답을 분리해서 사용했다."),
        cell(f"""from pathlib import Path
from IPython.display import Image, display
import pandas as pd
import matplotlib.pyplot as plt
root=Path({str(root)!r})
figures=root/'figures'
figures.mkdir(exist_ok=True)
data=pd.read_parquet(root/'all_results.parquet')
def section(name):
    return data[data.section.eq(name)].dropna(axis=1,how='all')
def show(fig,name):
    path=figures/(name+'.png')
    fig.tight_layout()
    fig.savefig(path,dpi=145)
    plt.close(fig)
    display(Image(filename=str(path)))
display(data.groupby('section').size().to_frame('rows'))
display(section('live/live'))"""),
        cell("""display(section('baseline/behavior'))
display(section('baseline/vision'))
display(section('baseline/pose_joints'))
p=section('baseline/propagation')
display(p)
fig,ax=plt.subplots(figsize=(8,4))
p[p.model.eq('rf_residual')].set_index('mode').rmse.plot.barh(ax=ax)
ax.set_title('Endpoint RMSE with one-joint oracle interventions')
show(fig,'propagation')"""),
        cell("""o=section('oof/forecasts').query("model=='rf_residual'")
display(o.pivot_table(index='train_mode',columns='sensor',values='rmse'))
f=section('deploy/updated_forecast')
display(f)
display(section('deploy/paired_gain'))
fig,ax=plt.subplots(figsize=(8,4))
f.set_index('mode').rmse.plot.barh(ax=ax)
ax.set_title('Full-frame endpoint RMSE')
show(fig,'forecast')"""),
        cell("""s=section('shared/shared')
display(s[s.sensor.isin(['camera','measured'])].groupby(['mode','sensor'])[['macro_f1','pose_mae','delta_rmse','future_ap']].mean())
display(section('balancing/balancing'))
g=section('shared/gradients')
display(g.groupby('task')[['norm','cosine_action','cosine_delta']].mean())
fig,ax=plt.subplots(figsize=(10,5))
s.pivot_table(index='sensor',columns='mode',values='macro_f1').plot.bar(ax=ax)
show(fig,'shared')"""),
        cell("""display(section('retrieval/knn_forecast'))
display(section('retrieval/domain_probes'))
r=section('retrieval/retrieval').query('k==10')
display(r)
fig,axs=plt.subplots(1,2,figsize=(13,5))
for ax,metric in zip(axs,['recall_at_k','pose_distance']):
    r.set_index('mode')[metric].plot.barh(ax=ax,title=metric)
show(fig,'retrieval')"""),
        cell("""u=section('deploy/deployed_uncertainty')
display(u)
display(section('deploy/future_failure'))
fig,ax=plt.subplots(figsize=(8,4))
u.set_index('joint').frame_coverage.plot.bar(ax=ax)
ax.axhline(.90,color='k',ls='--')
ax.set_ylim(.82,1.0)
ax.set_title('Group-held per-joint Validation coverage')
show(fig,'uncertainty')"""),
        cell("""p=pd.read_csv(root/'pareto.csv')
display(p)
display(section('benchmark/benchmark'))
display(section('export/export'))
fig,ax=plt.subplots(figsize=(8,5))
for row in p.itertuples():
    ax.scatter(row.p50_ms,row.delta_rmse,s=140*row.macro_f1)
    ax.annotate(row.mode,(row.p50_ms,row.delta_rmse),xytext=(3,4),textcoords='offset points')
ax.set(xlabel='Batch 1 p50 ms (output budgets differ)',ylabel='Validation endpoint RMSE')
show(fig,'pareto')""")]
    completed=NotebookClient(nb,kernel_name="python3",timeout=180).execute()
    nbformat.write(completed,root/"phase6.ipynb")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(**vars(p.parse_args()))
