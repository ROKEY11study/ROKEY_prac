"""Historical CLI with the original phase-eight observation import names."""
import argparse
import json
from pathlib import Path

import _runtime_compat  # Add sibling packages for historical script invocations.
from aihub_suction_data import GraspPoseDataset
from runtime.inference.product import (
    Observations as Phase8Observations,
    ProductInference as Phase8Product,
    predict_axis,
)


def run(manifest, data, split, index, robot_image, joints):
    model = Phase8Observations(manifest)
    dataset = GraspPoseDataset(data, model.config["product_dataset"], split)
    try:
        sample = dataset[index]
        return model.predict(sample["rgb"], sample["depth"], sample["label"]["camera_info"]["camera_intrinsic_param"],
                             robot_image=robot_image, joints=joints)
    finally:
        dataset.store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--split", default="val")
    parser.add_argument("--index", type=int, default=8)
    parser.add_argument("--robot-image", type=Path)
    parser.add_argument("--joints", type=float, nargs=6)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))
