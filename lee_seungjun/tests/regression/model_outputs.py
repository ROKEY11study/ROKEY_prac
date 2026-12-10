"""Capture exact model output for a few existing frames; keep raw cases outside Git."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from joblib import parallel_backend
import numpy as np
import pandas as pd
from PIL import Image
import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def remove_timing(value):
    if isinstance(value, dict):
        return {key: remove_timing(item) for key, item in value.items() if key not in {"latency_ms", "elapsed_ms"}}
    if isinstance(value, list):
        return [remove_timing(item) for item in value]
    return value


def verify_hashes(paths):
    checked = {}
    for ledger in paths:
        for name, record in json.loads(ledger.read_text()).items():
            path = Path(record["path"])
            actual = digest(path)
            if actual != record["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {name} ({path})")
            checked[name] = actual
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("bag_fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    from aihub_suction_data import GraspPoseDataset
    from aihub_suction_phase8_inference import Phase8Observations

    torch.set_num_threads(3)
    model = Phase8Observations(args.manifest)
    if args.compare:
        from runtime.inference.product import Observations
        assert Phase8Observations is Observations

    output = {}
    bag = np.load(args.bag_fixture, allow_pickle=False)
    bag_robot = args.output.with_name(f"{args.output.stem}_bag_robot.png")
    Image.fromarray(bag["robot"]).save(bag_robot)
    bag_intrinsics = dict(zip(("fx", "fy", "cx", "cy"), bag["intrinsics"]))
    output["gazebo_empty_detection"] = model.predict(
        bag["rgb"], bag["depth"], bag_intrinsics, robot_image=bag_robot)
    assert not output["gazebo_empty_detection"]["product_observation"]["product_categories"]

    manifest = json.loads(Path(model.config["robot_manifest"]).read_text())
    frames = pd.read_parquet(manifest["gallery_manifest"])
    frame = frames.loc[frames.role.eq("val") & frames.frame_id.astype(str).str.zfill(6).eq("000772")].iloc[0]
    robot_path = Path(manifest["results"]) / "extension/full_data/images/val/000772.jpg"
    joints = frame[[f"j{i}" for i in range(1, 7)]].to_numpy(np.float32)

    dataset = GraspPoseDataset(args.data_root, model.config["product_dataset"], "val")
    try:
        sample = dataset[9]
        rgb, depth = sample["rgb"], sample["depth"]
        camera = sample["label"]["camera_info"]["camera_intrinsic_param"]
        output["observed_camera"] = model.predict(rgb, depth, camera, robot_image=robot_path)
        output["measured_joints"] = model.predict(rgb, depth, camera, robot_image=robot_path, joints=joints)
        output["partial_joints"] = model.predict(rgb, depth, camera, robot_image=robot_path,
                                                  joints=np.where(np.arange(6) % 2, joints, np.nan))
        output["invalid_depth"] = model.predict(rgb, np.zeros_like(depth), camera)
    finally:
        dataset.store.close()
    output["invalid_joint_input"] = None
    try:
        model.robot.predict(robot_path, np.full(6, np.inf))
    except ValueError as error:
        output["invalid_joint_input"] = str(error)
    assert output["invalid_joint_input"]
    assert output["observed_camera"]["product_observation"]["product_categories"]
    assert output["measured_joints"]["robot_observation"]["sensor"]["model_route"] == "measured"

    phase10 = args.manifest.parent.parent / "suction_phase10"
    record = {
        "hashes": verify_hashes([phase10 / "frozen_models_after.json",
                                  phase10 / "additional_runtime_hashes.json"]),
        "fixtures": {"product": str(sample["sample_id"]), "robot": digest(robot_path),
                     "gazebo": digest(args.bag_fixture)},
        "predictions": remove_timing(output),
    }
    with args.output.open("x") as stream:
        json.dump(record, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if args.compare:
        previous = json.loads(args.compare.read_text())
        different = [case for case in output if previous["predictions"][case] != record["predictions"][case]]
        if previous != record:
            sys.exit(f"Exact comparison failed. Different model outputs: {different}")
    print(f"{len(output)} cases; {len(record['hashes'])} artifacts match recorded SHA-256")
    for case, result in output.items():
        if isinstance(result, dict):
            product = result["product_observation"]
            print(case, len(product["product_categories"]), len(product["candidates"]))


if __name__ == "__main__":
    with parallel_backend("sequential"):
        main()
