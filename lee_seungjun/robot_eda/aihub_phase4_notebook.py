"""Build and execute a notebook over the fourth follow-up outputs."""
import argparse
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient


def run(root, followup):
    tables = {
        "retrieval": "retrieval.csv", "j6_strata": "j6_strata.csv",
        "augmentation": "augmentation/augmentation.csv", "cr_holdout": "cr_holdout/augmentation.csv",
        "j6": "j6/j6.csv", "embedding": "embedding/embedding.csv",
        "forecast": "forecast/forecast.csv", "residual": "residual/residual.csv", "rare": "rare/rare.csv",
        "catalog": "catalog.csv",
    }
    frames = [pd.read_csv(root / path).assign(experiment=key) for key, path in tables.items()]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(root / "all_results.csv", index=False)
    combined.to_parquet(root / "all_results.parquet", index=False)
    notebook = nbformat.v4.new_notebook()
    markdown, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    notebook.cells = [
        markdown("# AI Hub 71713 4차 후속 연구\n\n기존 영상 ID 분할. 모델 선택은 Validation. 기존 Test는 재현 비교용."),
        code(f"""from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
root = Path({str(root)!r})
figures = root / 'figures'
figures.mkdir(exist_ok=True)
def save(fig, name):
    fig.tight_layout()
    fig.savefig(figures / f'{{name}}.png', dpi=150)
    plt.close(fig)
    display(Image(filename=str(figures / f"{{name}}.png")))
display(pd.read_csv(root/'retrieval.csv').filter(regex='seed|recall|forest|km_match|gmm_match'))"""),
        code("""sets = [('augmentation', 'Synthetic shifts'), ('cr_holdout', 'CR holdout')]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (key, title) in zip(axes, sets):
    table = pd.read_csv(root/key/'augmentation.csv').set_index('candidate')
    display(table)
    table[['clean','occlusion','resolution','background']].plot.barh(ax=ax, title=title)
save(fig, 'robustness')"""),
        code("""pose = pd.read_csv(root/'j6/j6.csv')
display(pose[pose.joint.eq('j6')])
display(pose[pose.role.eq('historical_test')])
display(pd.read_csv(root/'j6_strata.csv').query('rows >= 100 and axis != "product"'))
fig, ax = plt.subplots(figsize=(8,4))
pose[pose.joint.eq('j6') & pose.role.eq('val')].set_index('candidate').mae.plot.bar(ax=ax, title='Validation j6 MAE')
save(fig, 'j6')"""),
        code("""embedding = pd.read_csv(root/'embedding/embedding.csv')
display(embedding)
fig, axes = plt.subplots(1, 2, figsize=(12,5))
for ax, metric in zip(axes, ('standardized_pose_distance_at_10','knn_macro_f1')):
    embedding.set_index('candidate')[metric].plot.barh(ax=ax, title=metric)
save(fig, 'embedding')"""),
        code("""forecast = pd.read_csv(root/'forecast/forecast.csv')
display(forecast)
display(pd.read_csv(root/'residual/residual.csv'))
fig, ax = plt.subplots(figsize=(10,5))
forecast.query('role == "val"').pivot(index='mode',columns='gap',values='rmse').plot.barh(ax=ax, title='Validation joint change RMSE')
save(fig, 'forecast')"""),
        code(f"""display(pd.read_csv(root/'rare/rare.csv'))
curves = pd.read_parquet(root/'rare/pr_curves.parquet')
fig, ax = plt.subplots(figsize=(7,5))
for (candidate, role), data in curves.groupby(['candidate','role']):
    ax.plot(data.recall,data.precision,label=f'{{candidate}} {{role}}')
ax.set(xlabel='Recall',ylabel='Precision')
ax.legend(fontsize=8)
save(fig, 'rare_pr')
cases = pd.read_parquet(root/'rare/historical_test_predictions.parquet')
pixels = np.load(Path({str(followup)!r})/'cnn_full/pixels/pixels.npy',mmap_mode='r')
fig, axes = plt.subplots(3, 3, figsize=(9,8))
for line, (title, mask) in zip(axes, [('True positive',cases.actual & cases.predicted),
                                     ('False negative',cases.actual & ~cases.predicted),
                                     ('False positive',~cases.actual & cases.predicted)]):
    for ax, row in zip(line, cases[mask].nlargest(3,'score').itertuples()):
        ax.imshow(pixels[row.manifest_index])
        ax.axis('off')
        ax.set_title(f'{{title}} {{row.score:.3f}}')
save(fig,'rare_examples')"""),
        code("display(pd.read_csv(root/'catalog.csv'))"),
    ]
    executed = NotebookClient(notebook, timeout=180, kernel_name="python3").execute()
    nbformat.write(executed, root / "phase4.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("followup", type=Path)
    run(**vars(parser.parse_args()))
