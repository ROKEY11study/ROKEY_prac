"""Aggregate phase 5 evaluations and execute the comparison notebook."""
import argparse
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient


def run(root, phase4):
    stages=("rank","pose","rare","forecast","domains","masked","blending")
    tables={name:pd.read_parquet(root/name/"results.parquet") for name in stages}
    tables["roi_retrieval"]=pd.read_csv(root/"masked/roi_retrieval.csv")
    all_rows=pd.concat([table.assign(stage=name) for name,table in tables.items()],ignore_index=True)
    all_rows.to_csv(root/"all_results.csv",index=False)
    all_rows.to_parquet(root/"all_results.parquet",index=False)
    cell=nbformat.v4.new_code_cell
    notebook=nbformat.v4.new_notebook()
    notebook.cells=[nbformat.v4.new_markdown_cell(
        "# AI Hub 71713 · 5차 논문 기반 후속 연구\n\n동일 조건 대조군과 4차 참고값을 별도 표기한다."),
        cell(f"""from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
root=Path({str(root)!r})
phase4=Path({str(phase4)!r})
figures=root/'figures'
figures.mkdir(exist_ok=True)
all_rows=pd.read_parquet(root/'all_results.parquet')
def save(fig, name):
    path=figures/(name+'.png')
    fig.tight_layout()
    fig.savefig(path,dpi=130)
    plt.close(fig)
    display(Image(filename=str(path)))
display(all_rows.groupby('stage').size().to_frame('result_rows'))
display(pd.read_csv(phase4/'retrieval.csv').filter(regex='seed|recall10|km_match|gmm_match'))
display(pd.read_csv(phase4/'residual/residual.csv'))"""),
        cell("""sel=all_rows[all_rows.stage.isin(['rank','roi_retrieval'])]
results=sel.groupby('mode')[['recall1','recall5','recall10','recall20','pose_distance10','spearman']].mean()
display(results)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,m in zip(axs,['recall10','pose_distance10']):
    results[m].plot.barh(ax=ax,title=m)
save(fig,'retrieval')"""),
        cell("""pose=all_rows[all_rows.stage.eq('pose')].groupby('mode')[['mae','j6','j6_p99']].mean()
display(pose)
density=pd.read_parquet(root/'pose/density_error.parquet')
j6=density[density.joint.eq('j6')].groupby(['mode','bin']).mean(numeric_only=True)
fig,axs=plt.subplots(1,2,figsize=(11,4))
pose[['mae','j6']].plot.barh(ax=axs[0],title='Fit losses')
for mode,part in j6.groupby(level=0):
    axs[1].plot(part.train_count,part.mae,'o',label=mode)
axs[1].set(xscale='log',xlabel='Training bin count',ylabel='Validation j6 MAE')
axs[1].legend()
save(fig,'j6_density')"""),
        cell("""d=all_rows[all_rows.stage.eq('domains')]
display(d.pivot_table(index='mode',columns=['role','probe'],values='macro_f1'))
fig,ax=plt.subplots(figsize=(9,5))
d[d.role.eq('CR_holdout_final')].pivot_table(index='mode',columns='probe',values='macro_f1').plot.barh(ax=ax)
save(fig,'cr_holdout')"""),
        cell("""table=all_rows[all_rows.stage.eq('rare')]
display(table.groupby(['role','mode','tau'])[['macro_f1','ap','precision','recall','fpr']].mean())
curves=pd.read_parquet(root/'rare/pr_curves.parquet')
fig,ax=plt.subplots(figsize=(7,4))
for (m,s,t),part in curves.groupby(['mode','seed','tau']):
    ax.plot(part.recall,part.precision,label=f'{m} {s} {t}')
ax.set(xlabel='Recall',ylabel='Precision')
ax.legend()
save(fig,'rare')"""),
        cell("""m=all_rows[all_rows.stage.eq('masked')].pivot_table(index='mode',columns='probe',values='mae')
b=all_rows[all_rows.stage.eq('blending')].pivot_table(index='mode',columns='omitted',values='macro_f1')
display(m)
display(b)
fig,axs=plt.subplots(1,2,figsize=(12,4))
m.plot.barh(ax=axs[0],title='ROI pose MAE')
b.plot.barh(ax=axs[1],title='Fusion modality omission')
save(fig,'pose_fusion')"""),
        cell("""f=all_rows[all_rows.stage.eq('forecast')]
display(f.groupby(['mode','gap','role'])[['rmse','mae','nll_native','coverage90']].mean())
fig,ax=plt.subplots(figsize=(9,4))
f[f.role.eq('val')].pivot_table(index='mode',columns='gap',values='rmse').plot.barh(ax=ax)
save(fig,'forecast')""")]
    result=NotebookClient(notebook,timeout=150,kernel_name="python3").execute()
    nbformat.write(result,root/"phase5.ipynb")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase4",type=Path)
    run(**vars(parser.parse_args()))
