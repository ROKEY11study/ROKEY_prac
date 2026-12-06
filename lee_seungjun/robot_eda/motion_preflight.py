"""Read-only gate from AI Hub dataset coordinates to a documented simulator model."""

import argparse
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


RECORDED = tuple(f"j{i}" for i in range(1, 7))


class Blocked(ValueError):
    """A mandatory input, compatibility check, or runtime check failed."""


def vector(text, default):
    values = np.asarray(text.split() if text else default, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise Blocked("Invalid three-vector in URDF")
    return values


class RevoluteChain:
    def __init__(self, filename, base, tip):
        root = ET.parse(filename).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        links = []
        while tip != base:
            if tip not in by_child or len(links) >= len(by_child):
                raise Blocked(f"URDF has no valid chain from {base} to {tip}")
            joint = by_child[tip]
            links.append(joint)
            tip = joint.find("parent").get("link")
        self.chain = []
        self.names, bounds = [], []
        for joint in reversed(links):
            kind = joint.get("type")
            if kind not in ("fixed", "revolute") or joint.find("mimic") is not None:
                raise Blocked(f"Expected fixed/revolute joint without mimic, got {joint.get('name')}")
            origin, axis_data = joint.find("origin"), joint.find("axis")
            xyz = vector(origin.get("xyz") if origin is not None else None, (0,0,0))
            rpy = vector(origin.get("rpy") if origin is not None else None, (0,0,0))
            static = np.eye(4)
            static[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            static[:3, 3] = xyz
            axis = None
            if kind == "revolute":
                n = joint.get("name")
                axis = vector(axis_data.get("xyz") if axis_data is not None else None, (1,0,0))
                if np.linalg.norm(axis) == 0:
                    raise Blocked(f"Zero rotation axis for {n}")
                axis /= np.linalg.norm(axis)
                limit = joint.find("limit")
                if limit is None:
                    raise Blocked(f"Missing required joint limits for {n}")
                bounds.append([float(limit.attrib[key]) for key in ("lower", "upper", "velocity")])
                self.names.append(n)
            self.chain.append((static, axis))
        self.limits = np.asarray(bounds)
        if len(self.names) != 6 or not np.isfinite(self.limits).all():
            raise Blocked("The model must describe six bounded revolute joints.")
        if np.any(self.limits[:, 1] <= self.limits[:, 0]) or np.any(self.limits[:, 2] <= 0):
            raise Blocked("Invalid joint limit interval or velocity.")

    def fk(self, q):
        result = np.eye(4)
        positions = iter(q)
        for fixed, axis in self.chain:
            result = result @ fixed
            if axis is not None:
                result[:3, :3] = result[:3, :3] @ Rotation.from_rotvec(axis*next(positions)).as_matrix()
        return result

    def ik(self, goal, seed):
        def residual(q):
            return pose_difference(goal, self.fk(q))

        lower, upper = self.limits[:, :2].T
        result = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper),
                               gtol=1e-11, ftol=1e-11, xtol=1e-11, max_nfev=300)
        return result.x, np.linalg.norm(result.fun[:3]), np.linalg.norm(result.fun[3:])


def pose_difference(target, result):
    translation = result[:3, 3] - target[:3, 3]
    rotation = Rotation.from_matrix(target[:3, :3].T @ result[:3, :3]).as_rotvec()
    return np.r_[translation, rotation]


def read_trajectory(result_dir, product, mode, seed):
    folder = Path(result_dir)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run.get("dataset") != "AI Hub 71713":
        raise Blocked("Expected model-derived AI Hub 71713 run.")
    with gzip.open(folder / "trajectory_samples.csv.gz", "rt", encoding="utf-8", newline="") as data:
        rows = [r for r in csv.DictReader(data) if r["product"] == product and r["mode"] == mode
                and int(r["seed"]) == seed and r["method"] == "quintic"]
    if not rows or any(int(r["stage_count"]) != 4 for r in rows):
        raise Blocked("Four selected behavior stages are required for the full demonstration.")
    times = np.asarray([float(r["t"]) for r in rows])
    arrays = [np.asarray([[float(r[f"{kind}_{j}"]) for j in RECORDED] for r in rows])
              for kind in ("q", "v", "a")]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not np.isfinite(arrays).all():
        raise Blocked("Non-finite or out-of-order trajectory data.")
    return times, arrays


def validate_mapping(path, arrays):
    info = json.loads(path.read_text(encoding="utf-8"))
    evidence = info.get("evidence")
    if info.get("dataset") != "AI Hub 71713" or not isinstance(evidence, str) or not evidence.strip():
        raise Blocked("Dataset-specific calibration and its documentary evidence are required.")
    source, target = info["source"], info["simulator"]
    identifiers = tuple(source.get(k) for k in ("manufacturer", "model"))
    if not all(isinstance(x, str) and x.strip() for x in identifiers) or identifiers != tuple(
            target.get(k) for k in ("manufacturer", "model")):
        raise Blocked("Direct coordinate mapping requires the same identified robot; validated retargeting is separate.")
    if source.get("unit") not in ("rad", "deg"):
        raise Blocked("The logged angle unit requires documented confirmation.")
    from_urdf = RevoluteChain(path.parent / source["urdf"], source["base_link"], source["tool_link"])
    to_urdf = RevoluteChain(path.parent / target["urdf"], target["base_link"], target["tool_link"])
    mapping = info["joints"]
    indexed = {row["recorded"]: row for row in mapping}
    if len(mapping) != 6 or set(indexed) != set(RECORDED):
        raise Blocked("Document the source and simulator index for every recorded joint.")
    rows = [indexed[key] for key in RECORDED]
    source_names = [row["source_joint"] for row in rows]
    target_names = [row["simulator_joint"] for row in rows]
    if set(source_names) != set(from_urdf.names) or set(target_names) != set(to_urdf.names):
        raise Blocked("Joint mapping does not match both expanded URDF chains.")
    if any(row["direction"] not in (-1, 1) for row in rows):
        raise Blocked("Every logged joint direction must be documented as +1 or -1.")
    offset = np.asarray([row["zero_rad"] for row in rows], dtype=float)
    direction = np.asarray([row["direction"] for row in rows], dtype=float)
    accel = np.asarray([row["simulator_acceleration_rad_s2"] for row in rows], dtype=float)
    if not np.isfinite(offset).all() or not np.isfinite(accel).all() or np.any(accel <= 0):
        raise Blocked("Document finite joint zeros and positive acceleration limits.")
    scale = direction * (np.pi / 180 if source["unit"] == "deg" else 1)
    source_order = [source_names.index(name) for name in from_urdf.names]
    target_order = [target_names.index(name) for name in to_urdf.names]
    position, velocity, acceleration = arrays
    q = position*scale + offset
    mapped = (q[:, target_order], (velocity*scale)[:, target_order], (acceleration*scale)[:, target_order])
    positions, velocities, accelerations = mapped
    qsource = q[:, source_order]
    if (np.any(qsource < from_urdf.limits[:, 0]) or np.any(qsource > from_urdf.limits[:, 1])
            or np.any(positions < to_urdf.limits[:, 0]) or np.any(positions > to_urdf.limits[:, 1])):
        raise Blocked("A mapped sample exceeds a documented position limit.")
    if np.any(np.abs(velocities) > to_urdf.limits[:, 2]) or np.any(np.abs(accelerations) > accel[target_order]):
        raise Blocked("A mapped sample exceeds a documented velocity or acceleration limit.")
    target_fk = [to_urdf.fk(p) for p in positions]
    discrepancies = np.array([pose_difference(f, from_urdf.fk(p)) for f, p in zip(target_fk, qsource)])
    max_xyz = float(np.linalg.norm(discrepancies[:, :3], axis=1).max())
    max_angle = float(np.linalg.norm(discrepancies[:, 3:], axis=1).max())
    if max_xyz > 1e-4 or max_angle > 1e-4:
        raise Blocked("Source and simulator FK disagree on the mapped trajectory.")
    ik_errors = []
    check_indices = sorted({0, len(positions)//2, len(positions)-1})
    for i in check_indices:
        near_seed = positions[i] + .01
        _, pos_error, angle_error = to_urdf.ik(target_fk[i], near_seed)
        ik_errors.append((float(pos_error), float(angle_error)))
    if np.max(ik_errors) > 1e-4:
        raise Blocked("Numerical IK did not reproduce the sampled target poses within tolerance.")
    return dict(joint_names=to_urdf.names, samples=len(positions), fk_max_position_m=max_xyz,
                fk_max_orientation_rad=max_angle, ik_position_orientation_errors=ik_errors), positions


def check_moveit(positions, names, group):
    import rclpy
    from moveit_msgs.srv import GetStateValidity

    rclpy.init()
    node = rclpy.create_node("aihub_motion_validation")
    try:
        service = node.create_client(GetStateValidity, "/check_state_validity")
        if not service.wait_for_service(timeout_sec=5.):
            raise Blocked("MoveIt planning-scene service /check_state_validity is unavailable.")
        for index, q in enumerate(positions):
            req = GetStateValidity.Request()
            req.group_name = group
            req.robot_state.joint_state.name = names
            req.robot_state.joint_state.position = q.tolist()
            req.robot_state.is_diff = True
            future = service.call_async(req)
            rclpy.spin_until_future_complete(node, future, timeout_sec=3.)
            if not future.done() or future.exception() is not None or not future.result().valid:
                raise Blocked(f"Planning Scene rejected or could not validate trajectory sample {index}.")
        return {"state_validity": "all_discrete_samples_passed", "group": group}
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result_dir", type=Path)
    p.add_argument("--object", required=True, dest="product")
    p.add_argument("--mode", choices=("knn", "observed"), default="knn")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mapping", type=Path)
    p.add_argument("--moveit-group")
    args = p.parse_args()
    runtime = {"ros2": bool(shutil.which("ros2")), "gazebo": bool(shutil.which("gz")),
               "rclpy": importlib.util.find_spec("rclpy") is not None}
    try:
        if args.mapping is None:
            raise Blocked("AI Hub 71713: source robot identity and documented joint calibration are unavailable.")
        _, arrays = read_trajectory(args.result_dir, args.product, args.mode, args.seed)
        result, positions = validate_mapping(args.mapping, arrays)
        if args.moveit_group:
            if not runtime["rclpy"]:
                raise Blocked("Load an installed ROS 2 Jazzy environment to query MoveIt.")
            result.update(check_moveit(positions, result["joint_names"], args.moveit_group))
        print(json.dumps(dict(status="read_only_preflight", object=args.product, mode=args.mode,
                              results=result, runtime=runtime), ensure_ascii=False, indent=2))
    except (OSError, ET.ParseError, ValueError, KeyError, TypeError) as error:
        print(json.dumps(dict(status="blocked", reason=str(error), runtime=runtime), ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
