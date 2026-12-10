import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import torch

from runtime.artifacts import read_manifest
from runtime.geometry import backproject_depth_code
from runtime.models.product import ROIHeatmap, SurfacePointNet, UNetLite
from runtime.preprocessing.product import encode_region, points

PROJECT = Path(__file__).resolve().parents[2]


def test_manifest_retains_keys_and_paths(tmp_path):
    manifest = {"robot_manifest": "/workspace/results/robot.json", "point_checkpoint": "../model.pt",
                "point_operating": {"top_k": 5, "peak": 0}, "product_categories": None}
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps(manifest))
    assert read_manifest(file) == manifest


def test_heatmap_candidates_and_missing_mask():
    logits = torch.tensor([[[0., 1.], [2., 3.]]])
    mask = torch.ones((1, 1, 2, 2))
    result = points(logits, mask, 2, separation=0)
    np.testing.assert_array_equal(result, [[[.75, .75], [.25, .75]]])
    assert np.isnan(points(logits, mask * 0., 2)).all()


def test_row_major_mask_encoding_and_invalid_raw_depth():
    mask = np.array([[True, True, False], [False, True, False]])
    encoded = encode_region(mask)
    assert encoded == {"shape": [2, 3], "positive_runs": [[0, 2], [4, 1]]}
    decoded = np.zeros(mask.size, dtype=bool)
    for start, length in encoded["positive_runs"]:
        decoded[start:start + length] = True
    np.testing.assert_array_equal(decoded.reshape(encoded["shape"]), mask)
    camera = {"fx": 300., "fy": 300., "cx": 2., "cy": 2.}
    assert backproject_depth_code(np.zeros((5, 5), dtype=np.uint16), (2, 2), camera) is None
    assert backproject_depth_code(np.full((5, 5), 900), (2, 2), camera) == [0., 0., 900.]


def test_model_layer_names_and_legacy_class_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "robot_eda"))
    from aihub_suction_affordance import UNetLite as HistoricalUNet
    from aihub_suction_phase8_grasp import ROIHeatmap as HistoricalHeatmap
    from aihub_suction_pointnet import SurfacePointNet as HistoricalPointNet
    from aihub_suction_phase8_inference import Phase8Observations, Phase8Product
    from aihub_phase6_inference import Phase6Inference
    from runtime.inference.product import Observations, ProductInference
    from runtime.inference.robot import RobotObservations

    assert (HistoricalUNet, HistoricalHeatmap, HistoricalPointNet) == (UNetLite, ROIHeatmap, SurfacePointNet)
    assert pickle.loads(b"caihub_suction_affordance\nUNetLite\n.") is UNetLite
    assert (Phase8Observations, Phase8Product, Phase6Inference) == (Observations, ProductInference, RobotObservations)
    assert tuple(SurfacePointNet(False).state_dict()) == (
        "encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias",
        "head.0.weight", "head.0.bias", "head.2.weight", "head.2.bias",
    )
    assert "head.0.weight" in ROIHeatmap().state_dict()
    assert "last.1.weight" in UNetLite(5).state_dict()


def test_worker_import_does_not_import_research_entrypoints_or_initialize_cuda(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(PROJECT)}
    code = (
        "import sys, torch; import runtime.worker; "
        "assert not torch.cuda.is_initialized(); "
        "assert not any(name.startswith('aihub_') or name == 'optuna' for name in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, timeout=30)
