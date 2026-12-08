"""Render the executed follow-up notebook from locally generated study results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from nbclient import NotebookClient
import nbformat
import pandas as pd


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=135)
    plt.close(fig)


def plots(base):
    output = base / "figures"
    output.mkdir(exist_ok=True)
    for task in ("pose", "delta"):
        root = base / "loss" / task
        f, a = plt.subplots(figsize=(9, 4))
        for loss in pd.read_csv(root / "validation_ranking.csv").loss.unique():
            d = pd.read_csv(root / f"{loss}_42/curve.csv")
            a.plot(d.epoch, d.val_raw_rmse, label=loss)
        a.set(xlabel="Epoch", ylabel="Validation RMSE (recorded units)", title=task)
        a.legend(ncols=2, fontsize=8)
        save(f, output / f"{task}_loss.png")
    fusion = pd.read_csv(base / "fusion/metrics.csv")
    means = fusion[(fusion.policy == "ce") & (fusion.role == "val")].groupby(
        "strategy").macro_f1.agg(["mean", "std"]).sort_values("mean")
    means["mean"].plot.barh(xerr=means["std"], xlabel="Validation Macro F1", figsize=(8, 3.4))
    save(plt.gcf(), output / "fusion.png")
    failure = pd.read_csv(base / "fusion/failure_thresholds.csv")
    failure[failure.role.eq("val")].groupby(["role", "label"])[["recall", "precision", "ap"]].mean().to_csv(
        output / "failure_policy_average.csv")
    metric = base / "metric/metrics.csv"
    if metric.exists():
        scores = pd.read_csv(metric).query("role == 'val' and model == 'gmm'").groupby("method").agg(
            nmi=("nmi", "mean"), knn=("knn_macro_f1", "mean"))
        scores.sort_values("nmi").plot.barh(figsize=(8, 5))
        save(plt.gcf(), output / "embedding.png")
    holdout = pd.read_csv(base / "geometry/group_holdout.csv").query("test_slice == 'held_group'")
    holdout.pivot(index="holdout", columns="regime", values="macro_f1").plot.bar(
        ylim=(0, 1), ylabel="Validation Macro F1", figsize=(8, 4))
    save(plt.gcf(), output / "holdout.png")
    for task in ("action", "pose"):
        path = base / "cnn_full" / task / "historical_test.csv"
        if path.exists():
            frame = pd.read_csv(path)
            scores = frame.groupby(["backbone", "freeze", "view"])[["validation", "test"]].mean()
            scores.index = scores.index.map(lambda key: " / ".join(key))
            scores.plot.barh(figsize=(9, 3.8), xlabel="Macro F1" if task=="action" else "MAE")
            save(plt.gcf(), output / f"cnn_{task}.png")
    return output



def cnn_audit(base):
    from aihub_loss_ablation import summaries
    from aihub_state_pairs import FAILURE, JOINTS
    from aihub_vision_behavior import paired_interval

    src=base.parent/"extension"
    root=base/"cnn_full"
    if not (root/"pose/historical_test.csv").exists():
        return
    frame=pd.read_parquet(src/"full_data/frames.parquet")
    test=frame[frame.role.eq("test")].reset_index(drop=True)
    action=root/"action"
    lock=json.loads((action/"lock.json").read_text())
    y=pd.Categorical(test.behavior,categories=lock["classes"]).codes
    outcomes={}
    class_metrics=[]
    for seed in lock["seeds"]:
        key="_".join(map(str,(lock["backbone"],lock["freeze"],lock["view"],seed)))
        probabilities=softmax(np.load(action/key/"test_predictions.npy"),axis=1)
        pred=probabilities.argmax(1)
        precision,recall,f1,count=precision_recall_fscore_support(
            y,pred,labels=np.arange(len(lock["classes"])),zero_division=0)
        for i,label in enumerate(lock["classes"]):
            class_metrics.append(dict(seed=seed,behavior=label,precision=precision[i],recall=recall[i],
                f1=f1[i],support=count[i],average_precision=average_precision_score(y==i,probabilities[:,i])))
        ref=src/f"comparison/behavior/H_fusion_rgb_{seed}/historical_test/metrics_predictions.parquet"
        old=pd.read_parquet(ref)
        assert old.frame_id.equals(test.frame_id)
        previous=pd.Categorical(old.prediction,categories=lock["classes"]).codes
        outcomes[f"previous_fusion_seed{seed}"]=paired_interval(
            y,pred,previous,test.video_id,len(lock["classes"]))
        matched=action/f"{lock['backbone']}_frozen_{lock['view']}_{seed}"/"test_predictions.npy"
        if matched.exists():
            same=np.load(matched).argmax(1)
            outcomes[f"same_input_frozen_seed{seed}"]=paired_interval(
                y,pred,same,test.video_id,len(lock["classes"]))
    (base/"cnn_comparison_intervals.json").write_text(json.dumps(outcomes,indent=2))
    pd.DataFrame(class_metrics).to_csv(base/"cnn_action_classes.csv",index=False)
    pose=root/"pose"
    scale=joblib.load(pose/"joint_scaler.joblib")
    posture=joblib.load(src/"pairs/posture_models.joblib")
    actual=test[JOINTS].to_numpy(np.float32)
    rows=[]
    for path in sorted(pose.glob("*/test_predictions.npy")):
        predicted=scale.inverse_transform(np.load(path))
        rows.extend(dict(model=path.parent.name,**row) for row in summaries(
            actual,predicted,"historical_test",test.behavior.isin(FAILURE).to_numpy(),posture,"pose",None))
    pd.DataFrame(rows).to_csv(base/"cnn_pose_geometry.csv",index=False)


def build(base, report):
    if not all((base / name).exists() for name in ("cnn_comparison_intervals.json",
            "cnn_pose_geometry.csv", "cnn_action_classes.csv")):
        cnn_audit(base)
    figs = plots(base)
    md = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    cells = [
        md("# CNN 미세조정과 강건한 로봇 상태 추정\n\n"
           "Validation으로 설정을 고정했다. 기존 Test는 선행 분석 이력이 있는 재현용 분할이다.\n\n"
           f"[연구 보고서]({report})"),
        code(f"""from pathlib import Path
import pandas as pd
from IPython.display import display, Image
base=Path({str(base)!r})
figs=Path({str(figs)!r})
def table(path,query=None):
    target=base/path
    if target.exists():
        frame=pd.read_csv(target)
        display(frame.query(query) if query else frame)
def figure(name):
    p=figs/(name+".png")
    if p.exists():
        display(Image(filename=str(p)))"""),
        md("## CNN 미세조정과 융합"),
        code("""table('cnn_pilot/action/ranking.csv')
table('cnn_full/action/historical_test.csv')
table('cnn_full/pose/historical_test.csv')
for figure_name in ('cnn_action','cnn_pose','fusion'):
    figure(figure_name)"""),
        md("## 손실 함수, 관절 공간과 두 관측점"),
        code("""for task in ('pose','delta'):
    figure(task+'_loss')
    table('loss/'+task+'/metrics.csv',"role == 'val' and cohort == 'all' and joint == 'all'")
table('geometry/neighborhood.csv')
table('cnn_pose_geometry.csv',"joint == 'all' and cohort == 'all'")
table('geometry/classical_forecast.csv')"""),
        md("## Metric Learning, Holdout 및 합성 교란"),
        code("""figure('embedding')
figure('holdout')
table('metric/metrics.csv',"role == 'val' and model == 'gmm'")
table('shifts/background_control.csv')
table('rare_audit/historical_test.csv')
table('yolo_shifts/yolo_shifts.csv',"role == 'val'")"""),
    ]
    book = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name":"python3","language":"python","display_name":"Python 3"}})
    NotebookClient(book, timeout=120).execute()
    nbformat.validate(book)
    nbformat.write(book, base / "followup.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    build(args.base, args.report)
