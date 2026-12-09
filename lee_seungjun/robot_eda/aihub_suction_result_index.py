"""Index measured results by experiment while retaining the source and cohort."""
import argparse
import json
from pathlib import Path

import pandas as pd

EXPERIMENTS = {
    "product_detection": ("detection_scale_recall.csv", "detection_resolution_comparison.csv",
                          "detection_scale_recall_bootstrap.csv", "yolo_verified_multiclass/comparison.csv",
                          "yolo_verified_multiclass/class_ap.csv", "object_audit_verified/object_recall.csv",
                          "object_audit_verified/scene_product_metrics.csv", "product_taxonomy/aggregate.csv",
                          "product_taxonomy/class_agnostic_per_product.csv", "product_taxonomy/multiclass_per_product.csv",
                          "product_taxonomy/packaging_surface_f1.csv"),
    "product_segmentation": ("yolo_learning_curves.csv", "yolo_data_size_curve.csv",
                             "yolo_verified_holdout/validation_by_scale.csv",
                             "yolo_verified_holdout/held_metrics.csv", "yolo_domain_verified/held_domain_segmentation.csv",
                             "yolo_domain_verified/held_domain_iou_bootstrap.csv", "segmentation_pareto.csv"),
    "rgbd_point_and_outcome": ("rgbd_pilot.csv", "rgbd_verified_replay/rgbd_pilot.csv",
                               "mask_fusion_verified/mask_fusion_comparison.csv", "mask_fusion_verified/held_comparison.csv",
                               "mask_fusion_verified/point_baselines_test/point_baselines.csv"),
    "suction_regions": ("affordance.csv", "affordance_verified/affordance.csv", "selected_api_held/metrics.csv"),
    "suction_position_3d": ("geometry_verified_replay/position_3d_probe.csv",
                           "geometry_verified_replay/paired_bootstrap.csv", "geometry_error_cohorts.csv"),
    "suction_direction": ("geometry_verified_replay/direction_probe.csv", "robust_surface_comparison.csv",
                          "robust_surface_bootstrap.csv", "pointnet_verified/axis_comparison.csv",
                          "pointnet_verified/axis_paired_bootstrap.csv", "pointnet_verified/test_point_transfer.csv"),
    "recorded_outcome": ("outcome_calibration.csv", "outcome_calibration_cohorts.csv",
                         "outcome_point_transfer.csv", "predicted_outcome_verified/outcome_comparison.csv",
                         "predicted_outcome_extended/outcome_comparison.csv", "predicted_outcome_extended/cohort_metrics.csv",
                         "domain_outcome_verified/domain_outcome.csv",
                         "domain_outcome_verified/domain_outcome_bootstrap.csv"),
    "caption": ("caption_verified/caption_pilot.csv", "caption_text_audit.csv",
                "caption_cr_holdout/probes.csv", "caption_cr_holdout/retrieval.csv",
                "caption_cr_holdout/behavior_bootstrap.csv"),
    "offline_state_prediction": ("goal_verified_replay/offline_goal_probe.csv",
                                 "goal_verified_replay/offline_goal_ablation_bootstrap.csv",
                                 "offline_goal_weighted_knn.csv", "phase6_7_shared_endpoint_comparison.csv",
                                 "predicted_offline_context/context_paired_bootstrap.csv",
                                 "joint_retrieval_verified/metrics.csv", "joint_retrieval_verified/paired_bootstrap.csv",
                                 "offline_context_state/metrics.csv", "offline_context_state/paired_bootstrap.csv",
                                 "offline_context_state/behavior_per_class.csv", "offline_context_state/joint_per_axis.csv"),
    "label_inventory": ("full_eda/product_categories.csv", "full_eda/product_geometry_quantiles.csv",
                        "full_eda/robot_field_coverage.csv", "full_eda/robot_behavior_speed_trajectory.csv",
                        "full_eda/camera_summary.csv", "full_eda/joint_projection_variance.csv"),
    "resources": ("io_benchmark_comparison.csv", "selected_inference_benchmark.csv"),
}

SETTINGS = ("seed", "epoch", "size_pct", "batch", "workers", "radius", "k", "neighbors",
            "weight", "threshold", "position", "percent", "bin")


def export(output):
    rows = []
    coverage = []
    for task, names in EXPERIMENTS.items():
        for name in names:
            path = output / name
            coverage.append(dict(task=task, source=name, present=path.is_file()))
            if not path.is_file():
                continue
            data = pd.read_csv(path)
            metrics = [field for field in data.select_dtypes(include="number").columns if field not in SETTINGS]
            context = [field for field in data.columns if field not in metrics]
            for index, row in data.iterrows():
                tags = json.dumps({col: row[col] for col in context if pd.notna(row[col])},
                                  ensure_ascii=False, default=str)
                rows.extend(dict(task=task, source=name, source_row=index+1, context=tags,
                                 metric=metric, value=float(row[metric]))
                            for metric in metrics if pd.notna(row[metric]))
    table = pd.DataFrame(rows)
    table.to_csv(output / "research_results.csv", index=False)
    table.to_parquet(output / "research_results.parquet", index=False)
    pd.DataFrame(coverage).to_csv(output / "research_result_sources.csv", index=False)
    print(f"{len(table)} measured values from {table.source.nunique()} source files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
