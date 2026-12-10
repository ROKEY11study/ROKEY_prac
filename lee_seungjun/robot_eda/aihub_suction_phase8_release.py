"""Bundle the locked phase-eight model and check its offline runtime contract."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient
import numpy as np
import pandas as pd
import torch

from aihub_suction_data import GraspPoseDataset
from aihub_suction_offline_inference import OfflineObservations
from aihub_suction_phase8_inference import Phase8Observations


def lock(output):
    path = output / "phase8_selected_manifest.json"
    cfg = json.loads((output / "grasp_selection/selected.json").read_text())
    segmentation = json.loads((output / "segmentation_extended/selected.json").read_text())
    category = json.loads((output / "product_selection/selected.json").read_text())
    cfg["display_segmentation"] = segmentation["checkpoint"]
    cfg["product_categories"] = category
    cfg["schema"] = "phase8-offline-observations-v1"
    action = output / "behavior_ordinary"
    audit = pd.read_csv(action / "group_audit.csv").set_index("candidate")
    picked = json.loads((action / "selected.json").read_text())
    if picked["epoch"] > 0 and audit.loc["selected", "macro_f1"] >= audit.loc["baseline", "macro_f1"] and (
                        audit.loc["selected", "normal_f1"] >= audit.loc["baseline", "normal_f1"]-.01):
        cfg["robot_action_checkpoint"] = picked["checkpoint"]
    cfg["robot_action_promotion"] = "phase8_group_audit" if "robot_action_checkpoint" in cfg else "retain_phase6"
    files = [cfg[key] for key in ("product_dataset", "display_segmentation", "point_segmentation", "point_checkpoint",
                                "region_checkpoint", "robot_manifest")]
    files += category["checkpoint"] + ([cfg["axis_checkpoint"]] if cfg.get("axis_checkpoint") else cfg["phase7_axis"])
    if cfg.get("robot_action_checkpoint"):
        files.append(cfg["robot_action_checkpoint"])
    if not all(Path(path).is_file() for path in files):
        raise FileNotFoundError("A locked phase-eight model artifact is missing")
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False)+"\n")
    return path


def benchmark(data, previous, output, manifest, robot_image):
    cfg = json.loads(manifest.read_text())
    ds = GraspPoseDataset(data, cfg["product_dataset"], "val")
    path_ids = pd.read_parquet(output / "rgbd_cache/val_cohort.parquet")
    example_set = set(path_ids.sample(n=18, random_state=287).sample_id)
    cohort = ds.rows.loc[ds.rows.sample_id.isin(example_set)].index
    try:
        inputs = [(sample["rgb"], sample["depth"], sample["label"]["camera_info"]["camera_intrinsic_param"])
                  for sample in (ds[i] for i in cohort)]
    finally:
        ds.store.close()
    rows = []
    for name, wrapper, configuration in (("phase7", OfflineObservations, previous / "offline_selected_manifest.json"),
                                          ("phase8", Phase8Observations, manifest)):
        runtime = wrapper(configuration)
        modes = (("product", None), ("product_and_robot", robot_image)) if robot_image else (("product", None),)
        for mode, robot in modes:
            for sample in inputs[:4]:
                runtime.predict(*sample, robot_image=robot)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                for sample in inputs[4:]:
                    torch.cuda.synchronize()
                    begin = perf_counter()
                    prediction = runtime.predict(*sample, robot_image=robot)
                    torch.cuda.synchronize()
                    times.append((perf_counter()-begin)*1000)
                    if prediction["product_observation"]["success_probability"] is not None:
                        raise ValueError("An offline candidate has no verified outcome")
            p50, p95, p99 = np.quantile(times, [.5,.95,.99])
            rows.append(dict(system=name, mode=mode, batch=1, items=len(times), gpu=torch.cuda.get_device_name(),
                             latency_p50_ms=p50, latency_p95_ms=p95, latency_p99_ms=p99,
                             peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        if name == "phase8":
            (output / "example_inference.json").write_text(json.dumps(prediction, ensure_ascii=False, allow_nan=False, indent=2))
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "inference_benchmark.csv", index=False)
    summary.to_parquet(output / "inference_benchmark.parquet", index=False)


def notebook(output):
    out = nbformat.v4.new_notebook()
    out.cells.append(nbformat.v4.new_markdown_cell("# AI Hub 진공 흡착 연구 8차\n\n학습을 재실행하지 않고 고정 산출물을 읽는다."))
    cell = nbformat.v4.new_code_cell
    out.cells.append(cell(f"""from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, Image
root=Path({str(output)!r})
figures=root/'figures'
figures.mkdir(exist_ok=True)
def show_plot(ax, name):
    canvas=ax.get_figure()
    canvas.tight_layout()
    canvas.savefig(figures/(name+'.png'),dpi=150)
    plt.close(canvas)
    display(Image(filename=str(figures/(name+'.png'))))
display(json.loads((root/'phase8_selected_manifest.json').read_text()))"""))
    out.cells.append(cell("""detection=pd.read_csv(root/'semantic_expanded/fit/results.csv')
detection.columns=detection.columns.str.strip()
show_plot(detection.plot(x='epoch',y=['metrics/mAP50(B)','metrics/mAP50-95(B)'],ylabel='Box mAP',xlabel='Epoch'), 'semantic_curve')
for p in ('product_selection/development/metrics.csv','product_selection/holdout/metrics.csv','segmentation_extended/development_metrics.csv',
          'segmentation_reference_full/aggregate.csv','segmentation_selected_full/aggregate.csv','mask_reference_full/metrics.csv',
          'mask_selected_full/metrics.csv','product_selection/holdout/cohort_object_recall.csv'):
    display(pd.read_csv(root/p))"""))
    out.cells.append(cell("""location=pd.concat([pd.read_csv(root/'grasp'/f'point_{kind}_curve.csv') for kind in ('baseline','expanded','roi')])
show_plot(location.pivot(index='epoch',columns='kind',values='pck_50').plot(marker='o',ylabel='PCK@50'), 'point_curve')
show_plot(pd.read_csv(root/'grasp/region_curve.csv').plot(x='epoch',y='iou',ylabel='Region IoU',marker='o'), 'region_curve')
values=pd.read_csv(root/'grasp_selection/holdout_summary.csv')
display(values.query("grouping == 'overall'"))
display(pd.read_csv(root/'grasp_selection/axis_by_CR.csv'))"""))
    out.cells.append(cell("""for p in ('robot_baseline/behavior_classes.csv','robot_baseline/endpoint_regression.csv','behavior_ordinary/group_audit.csv','behavior_cr/historical_cr.csv','inference_benchmark.csv'):
    display(pd.read_csv(root/p))"""))
    executed = NotebookClient(out, timeout=180, kernel_name="python3").execute()
    nbformat.write(executed, output / "suction_phase8.ipynb")


def export(output):
    inputs = ("product_selection/holdout/metrics.csv", "product_selection/development/metrics.csv",
              "segmentation_extended/development_metrics.csv", "segmentation_reference_full/aggregate.csv",
              "segmentation_selected_full/aggregate.csv", "mask_reference_full/metrics.csv", "mask_selected_full/metrics.csv",
              "product_selection/holdout/cohort_scene_f1.csv", "product_selection/holdout/cohort_object_recall.csv",
              "grasp_selection/holdout_summary.csv", "grasp_selection/axis_by_CR.csv", "robot_baseline/behavior_classes.csv",
              "robot_baseline/endpoint_regression.csv", "behavior_ordinary/group_audit.csv", "behavior_cr/historical_cr.csv",
              "inference_benchmark.csv")
    lines = []
    for p in inputs:
        for row_id, row in pd.read_csv(output / p).iterrows():
            for key, value in row.items():
                if isinstance(value, (int,float)) and not pd.isna(value):
                    lines.append(dict(source=p, row=int(row_id+1), metric=key, value=float(value)))
    combined = pd.DataFrame(lines)
    combined.to_csv(output / "all_results.csv", index=False)
    combined.to_parquet(output / "all_results.parquet", index=False)


def run(data, previous, output, robot_image):
    manifest = lock(output)
    benchmark(data, previous, output, manifest, robot_image)
    export(output)
    notebook(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "previous", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--robot-image", type=Path)
    run(**vars(parser.parse_args()))
