"""Render fixed-cohort inference diagnostics and matched model comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from nbformat import v4 as notebook
import nbformat
from nbclient import NotebookClient


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/f"{name}.png",dpi=125)
    plt.close(fig)


def detections(history, out, segment=False):
    frame=pd.read_csv(history)
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    losses=["train/box_loss","val/box_loss","train/cls_loss","val/cls_loss",
            "train/dfl_loss","val/dfl_loss"]
    if segment:
        losses += ["train/seg_loss","val/seg_loss"]
    for key in losses:
        ax[0].plot(frame["epoch"],frame[key],marker="o",label=key)
    ax[0].set(xlabel="Epoch",ylabel="Loss",title="Segmentation" if segment else "Detection")
    ax[0].legend(fontsize=7)
    suffix="M" if segment else "B"
    for metric in ("mAP50","mAP50-95","recall","precision"):
        key=f"metrics/{metric}({suffix})"
        ax[1].plot(frame["epoch"],frame[key],marker="o",label=key)
    ax[1].set(xlabel="Epoch",ylabel="Validation metric")
    ax[1].legend(fontsize=7)
    save(fig,out,"segmentation_history" if segment else "detection_history")


def gallery(root, manifest, cache, out):
    raw=pd.read_parquet(manifest).set_index("frame_id")
    roles=json.loads((cache/"config.json").read_text())["roles"]
    entries=[]
    quality=[]
    details={}
    for shard in sorted(cache.glob("*.npz")):
        with np.load(shard) as segment:
            ids=segment["frame_id"]
            for role in (r for r in ("val","test") if r in roles):
                mask=raw.loc[ids,"role"].eq(role).to_numpy()
                for mode in ("mask_iou","detection_iou"):
                    candidates=np.flatnonzero(mask)
                    scores=segment[mode][candidates]
                    quality.extend((role,mode,float(score)) for score in scores)
                    ids_worst=candidates[np.argsort(scores)[:4]]
                    for i in ids_worst:
                        key=ids[i]
                        entries.append((role,mode,float(segment[mode][i]),key))
                        details[key]=(segment["mask_bits"][i].copy(),
                                      segment["detection_box"][i].copy() if "detection_box" in segment else None)
    iou=pd.DataFrame(quality,columns=["role","metric","iou"])
    iou["below_50"]=iou.iou.lt(.5)
    iou["below_75"]=iou.iou.lt(.75)
    iou.groupby(["role","metric"]).agg(rows=("iou","size"),mean_iou=("iou","mean"),
        median_iou=("iou","median"),below_50=("below_50","sum"),below_75=("below_75","sum")
    ).to_csv(out/"iou_summary.csv")
    ranked=pd.DataFrame(entries,columns=["role","metric","score","frame_id"]).sort_values(
        ["role","metric","score","frame_id"]).groupby(["role","metric"]).head(4)
    ranked.to_csv(out/"low_iou_frames.csv",index=False)
    for (role,metric), selected in ranked.groupby(["role","metric"]):
        fig,axes=plt.subplots(len(selected),3,figsize=(12,3.1*len(selected)),squeeze=False)
        for ax,row in zip(axes,selected.itertuples()):
            frame=raw.loc[row.frame_id]
            with Image.open(root/frame.image_path) as im:
                rgb=np.array(im.convert("RGB"))
            polygon=np.array(json.loads((root/frame.json_path).read_bytes())["objects"][0][
                "segmentation_points"]).reshape(-1,2)
            _, width=rgb.shape[:2]
            height=rgb.shape[0]
            bits, box=details[row.frame_id]
            masks=np.unpackbits(bits,axis=1).reshape(2,80,80)
            for cell in ax:
                cell.imshow(rgb)
                cell.axis("off")
            ax[0].set_title(f"Original {row.frame_id}")
            ax[1].add_patch(Polygon(polygon,closed=True,fill=True,fc="#08cbbb44",
                                    ec="#03d5c6",linewidth=.9))
            ax[1].set_title("Ground truth polygon")
            if metric=="detection_iou" and box is not None:
                ratio=640/max(width,height)
                left=(640-round(width*ratio))//2
                top=(640-round(height*ratio))//2
                x0,y0,x1,y1=(box-np.array([left,top,left,top]))/ratio
                if row.score:
                    ax[2].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="#ffad19",linewidth=1.8))
            else:
                ax[2].imshow(np.ma.masked_equal(masks[0],0),cmap="autumn",alpha=.5,
                             extent=(0,width,height,0),interpolation="nearest")
            ax[2].set_title(f"Prediction | {metric}={row.score:.3f}")
        save(fig,out,f"{role}_{metric}_failure_gallery")


def comparison(base,out):
    behavior=base/"comparison/behavior"
    frame=pd.read_csv(behavior/"metrics.csv")
    main=frame[~frame.model.str.startswith(("oracle_","ablation_"))]
    means=main.groupby(["model","role"]).macro_f1.agg(["mean","std"]).reset_index()
    wide=means.pivot(index="model",columns="role",values="mean").sort_values("val")
    wide.plot.barh(figsize=(8,6),xlabel="Macro F1")
    save(plt.gcf(),out,"behavior_comparison")
    locked=json.loads((behavior/"locked.json").read_text())
    seed=locked["seeds"][0]
    registry=locked["models"]
    chosen=locked["selected"]
    labels=locked["classes"]
    key=chosen if chosen in registry else f"{chosen}_{seed}"
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    failure_classes=[labels.index("파지 실패"),labels.index("상품 이송 실패")]
    for axis,label,title in zip(axes,failure_classes,("Grasp failure","Transfer failure")):
        for model in dict.fromkeys(["B_knn",f"D_deep_{seed}",key]):
            p=behavior/model/"historical_test"/f"pr_{label}.csv"
            curve=pd.read_csv(p)
            axis.step(curve.recall,curve.precision,where="post",label=model)
        axis.set(xlabel="Recall",ylabel="Precision",title=title)
        axis.legend(fontsize=7)
    save(fig,out,"failure_pr")
    same=frame[(frame.role=="val") & (frame.seed==seed)].set_index("model")
    ablation=same[same.index.str.startswith("ablation_")].macro_f1-same.loc["D_deep","macro_f1"]
    ablation.sort_values().plot.barh(figsize=(7,4),xlabel="Validation Macro F1 change vs D")
    save(plt.gcf(),out,"ablation")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for key in dict.fromkeys((f"C_mlp_{seed}",f"D_deep_{seed}",key)):
        path=behavior/key/"learning.csv"
        if not path.exists():
            continue
        history=pd.read_csv(path)
        for role,style in (("train","-"),("val","--")):
            for ax,metric in zip(axes,("loss","macro_f1")):
                ax.plot(history.epoch,history[f"{role}_{metric}"],linestyle=style,label=f"{key} {role}")
                ax.set(xlabel="Epoch",ylabel=metric)
                ax.legend(fontsize=6)
    save(fig,out,"behavior_learning_curves")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for axis,name in zip(axes,("B_knn",key)):
        matrix=pd.read_csv(behavior/name/"historical_test"/"metrics_confusion.csv",index_col=0)
        axis.imshow(matrix,cmap="Blues")
        for (i,j),n in np.ndenumerate(matrix.to_numpy()):
            if n:
                axis.text(j,i,int(n),ha="center",va="center",fontsize=8,
                          color="white" if n>matrix.to_numpy().max()/2 else "black")
        axis.set(title=name,xlabel="Predicted label index",ylabel="True label index")
    save(fig,out,"historical_confusion")
    costs=main[(main.role=="val") & main.seconds.notna()].groupby("model")[
        ["macro_f1","seconds"]].mean()
    fig,ax=plt.subplots(figsize=(8,5))
    ax.scatter(costs.seconds,costs.macro_f1)
    for name,row in costs.iterrows():
        ax.annotate(name,(row.seconds,row.macro_f1),fontsize=7,xytext=(3,3),textcoords="offset points")
    ax.set(xlabel="Per-seed head fit and validation (s)",ylabel="Validation Macro F1")
    save(fig,out,"cost_accuracy")
    path=behavior/"learning_by_data_size.csv"
    if path.exists():
        learning=pd.read_csv(path)
        fig,ax=plt.subplots(figsize=(7,4))
        for name,subset in learning.groupby("model"):
            endpoint=frame[(frame.role=="val") & (frame.seed==seed) & (frame.model==name)].macro_f1.iloc[0]
            ax.plot(np.r_[subset.train_fraction,1],np.r_[subset.validation_macro_f1,endpoint],
                    marker="o",label=name)
        ax.set(xlabel="Fraction of training videos",ylabel="Validation Macro F1")
        ax.legend()
        save(fig,out,"learning_by_data_size")
    for role in ("val","historical_test"):
        indexes=[labels.index("파지 실패"),labels.index("상품 이송 실패")]
        rows=[]
        for name in registry:
            p=behavior/name/role/"metrics_classes.csv"
            if not p.exists():
                continue
            metrics=pd.read_csv(p,index_col=0)
            for loc,title in zip(indexes,("grasp failure","transfer failure")):
                values=metrics.loc[labels[loc]]
                rows.append(dict(model=name,role=role,kind=title,precision=values.precision,
                                 recall=values.recall,f1=values["f1-score"],support=values.support))
        output=pd.DataFrame(rows)
        output.to_csv(out/f"{role}_failure_by_model.csv",index=False)
        selected=output[output.model.isin(dict.fromkeys(("B_knn",f"D_deep_{seed}",
            f"E_rgb_{seed}",f"G_mask_{seed}",f"H_fusion_rgb_{seed}",f"J_fusion_mask_{seed}",key)))]
        selected.pivot(index="model",columns="kind",values="f1").plot.barh(
            figsize=(8,5),xlabel=f"{role} class F1")
        save(plt.gcf(),out,f"{role}_failure_f1")


def build_notebook(base,out,report):
    md=notebook.new_markdown_cell
    code=notebook.new_code_cell
    cells=[md("# RobotArm 비전과 관절 상태 비교\n\n[연구 보고서]("+str(report)+")"),
           code(f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
base = Path({str(base)!r})
figures = Path({str(out)!r})
def chart(name):
    p = figures / (name + ".png")
    if p.exists():
        display(Image(filename=str(p)))
def table(relative):
    p = base / relative
    if p.exists():
        display(pd.read_csv(p))
table("pairs/pair_counts.csv")
table("pairs/new_failure_counts.csv")'''),
           md("## RobotArm 검출 및 분할"),
           code("""chart("detection_history")
chart("segmentation_history")
chart("val_detection_iou_failure_gallery")
chart("val_mask_iou_failure_gallery")
for p in ["full_seg/detector.json", "detection_historical_test/detector.json", "full_embedding/summary.json"]:
    p = base / p
    if p.exists():
        print(p.parent.name, json.loads(p.read_text()))"""),
           md("## 동일 평가 집합의 행동 분류 비교"),
           code('''table("comparison/behavior/summary.csv")
chart("behavior_comparison")
chart("failure_pr")
chart("ablation")
chart("behavior_learning_curves")
chart("val_failure_f1")
chart("historical_test_failure_f1")
chart("historical_confusion")
chart("cost_accuracy")
chart("learning_by_data_size")'''),
           md("## 관절 회귀, 표현 공간과 관측점 상태 전이"),
           code('''table("comparison/regression/metrics.csv")
table("feature_space/scores.csv")
table("next_state/delta_metrics.csv")
p = base / "next_state/failure_metrics.csv"
if p.exists():
    d = pd.read_csv(p)
    display(d[d.cohort.eq("nonfailure_current") & d.threshold.eq("val_fpr_1pct")])''')]
    nb=notebook.new_notebook(cells=cells,metadata={"kernelspec":
                             {"display_name":"Python 3","language":"python","name":"python3"}})
    NotebookClient(nb,timeout=90,kernel_name="python3").execute()
    nbformat.validate(nb)
    nbformat.write(nb,base/"state_extension.ipynb")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","base","detection_history","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--pilot",action="store_true")
    args=cli.parse_args()
    output=args.base/("pilot_figures" if args.pilot else "figures")
    output.mkdir(parents=True,exist_ok=True)
    detections(args.detection_history,output)
    kind="pilot" if args.pilot else "full"
    gallery(args.root,args.base/f"{kind}_data/frames.parquet",args.base/f"{kind}_embedding",output)
    seg=args.base/f"{kind}_seg/fit/results.csv"
    if seg.exists():
        detections(seg,output,segment=True)
    if not args.pilot:
        comparison(args.base,output)
        build_notebook(args.base,output,args.report)
