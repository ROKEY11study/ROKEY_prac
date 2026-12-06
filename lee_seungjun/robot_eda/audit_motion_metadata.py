"""Audit the public-schema motion fields in the locally available AI Hub JSON."""

import argparse
from collections import Counter
import json
from math import isfinite
import os
from pathlib import Path


def summarize(root):
    matrix_counts, cameras, speeds, trajectories, intrinsics = (Counter() for _ in range(5))
    first_in_video = {}
    videos_joint_changed, videos_tf_changed = set(), set()
    files = valid_joints = valid_times = complete = invalid_tf = both_changed = 0
    homogeneous = 0
    joint_min, joint_max = [float("inf")]*6, [-float("inf")]*6
    other_equal = 0
    for item in os.scandir(root):
        if not item.name.endswith(".json") or not item.is_file():
            continue
        with open(item.path, encoding="utf-8-sig") as stream:
            data = json.load(stream)
        files += 1
        matrix = data.get("robot_tf", {}).get("tf_4x4")
        if not isinstance(matrix, list) or len(matrix) != 16 or not all(
                isinstance(x, (int, float)) and isfinite(x) for x in matrix):
            invalid_tf += 1
            matrix = None
        else:
            matrix = tuple(matrix)
            matrix_counts[matrix] += 1
            homogeneous += matrix[-4:] == (0, 0, 0, 1)
            other_equal += list(matrix) == data.get("chessboard_tf", {}).get("tf_4x4")
        joint = tuple(data.get("robot_joint_value", {}).get(f"j{i}") for i in range(1, 7))
        if all(isinstance(x, (int, float)) and isfinite(x) for x in joint):
            valid_joints += 1
            joint_min = list(map(min, joint_min, joint))
            joint_max = list(map(max, joint_max, joint))
        else:
            joint = None
        camera = data.get("camera_info", {})
        cameras[str(camera.get("camera_name"))] += 1
        intrinsics[json.dumps(camera.get("camera_intrinsic_param"), sort_keys=True)] += 1
        speeds[str(data.get("robot_speed"))] += 1
        trajectories[str(data.get("robot_trajectory"))] += 1
        keys = data.get("data_key", {})
        video = keys.get("video")
        try:
            time = float(keys.get("time"))
        except (ValueError, TypeError):
            time = float("nan")
        valid_times += isfinite(time)
        if matrix is None or joint is None or not video or not isfinite(time):
            continue
        complete += 1
        if video not in first_in_video:
            first_in_video[video] = (matrix, joint)
        else:
            first_matrix, first_joint = first_in_video[video]
            if joint != first_joint:
                videos_joint_changed.add(video)
            if matrix != first_matrix:
                videos_tf_changed.add(video)
            both_changed += joint != first_joint and matrix != first_matrix
    return dict(files=files, matrices=matrix_counts.total(), unique_matrices=len(matrix_counts),
                distinct_matrix_values=[dict(frequency=n, row_major=list(m)) for m, n in matrix_counts.most_common(10)],
                homogeneous_bottom_row=homogeneous, invalid_transform_fields=invalid_tf,
                equals_chessboard_tf=other_equal, joint_rows=valid_joints, timestamp_rows=valid_times,
                joint_min=joint_min if valid_joints else None, joint_max=joint_max if valid_joints else None,
                complete_rows=complete, videos=len(first_in_video), videos_joint_changed=len(videos_joint_changed),
                videos_tf_changed=len(videos_tf_changed),
                videos_both_changed=len(videos_joint_changed & videos_tf_changed),
                rows_both_changed_from_first=both_changed, speed_categories=dict(speeds),
                trajectory_categories=dict(trajectories), camera_names=dict(cameras),
                unique_intrinsics=len(intrinsics))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("roots", type=Path, nargs="+")
    args = cli.parse_args()
    result = {p.name: summarize(p) for p in args.roots}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
