import hashlib
import json
import os
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from gazebo_preview_geometry import PreviewArm
from joint_interpolation import METHODS
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

JOINTS = tuple(f"j{i}" for i in range(1, 7))
OBJECTS = ("감시카메라", "마우스", "계란", "휴대용에어펌프", "헤어밴드")
WORLD_FRAME = "preview_world"
MAX_SAMPLES = 5001
MAX_WAYPOINTS = 64
# Only observational state is latched. Commands enter through actions and services.
LATEST = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SENSOR = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
RECORD = QoSProfile(depth=10)
EDA = Path(os.environ.get("ROKEY_PREVIEW_REPO", Path.cwd())) / "robot_eda"

DEFAULTS = {
    "object_name": "계란", "behavior": "", "generation_mode": "knn",
    "interpolation_method": "quintic", "random_seed": 42, "candidate_count": 64,
    "stage_duration": 2.0, "sample_period": 0.02, "playback_rate": 1.0, "loop": False,
    "model_path": str(EDA), "mapping_path": str(EDA / "gazebo_preview_mapping.json"),
    "validation_enabled": True,
}


def bounded(value, name, lower, upper):
    if not np.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be between {lower} and {upper}.")
    return value


def valid_setting(name, value):
    choices = {"object_name": OBJECTS, "generation_mode": ("knn", "observed"),
               "interpolation_method": METHODS}
    ranges = {"random_seed": (0, 2**63-1), "candidate_count": (1, 512),
              "stage_duration": (.001, 60.), "sample_period": (.001, 60.),
              "playback_rate": (.05, 8.)}
    if name in choices and value not in choices[name]:
        raise ValueError(f"Unsupported {name}: {value}.")
    if name in ranges:
        bounded(value, name, *ranges[name])
    if name in ("model_path", "mapping_path") and not Path(value).exists():
        raise ValueError(f"Missing {name}: {value}.")


def configure(node, names, *, restart=()):
    for name in names:
        valid_setting(name, node.declare_parameter(name, DEFAULTS[name]).value)

    def change(parameters):
        try:
            for parameter in parameters:
                name = parameter.name
                if name in restart and parameter.value != setting(node, name):
                    raise ValueError(f"{name} requires a restart.")
                if name == "use_sim_time" and parameter.value:
                    raise ValueError("Preview uses wall time without a Gazebo /clock bridge.")
                if name in names:
                    valid_setting(name, parameter.value)
        except ValueError as error:
            return SetParametersResult(successful=False, reason=str(error))
        return SetParametersResult(successful=True)

    if setting(node, "use_sim_time"):
        raise ValueError("Set use_sim_time to false for this preview.")
    node.add_on_set_parameters_callback(change)


def setting(node, name):
    return node.get_parameter(name).value


def resolve_selection(node, selection, *, use_behavior_default=True):
    selection.object_name = selection.object_name or setting(node, "object_name")
    selection.mode = selection.mode or setting(node, "generation_mode")
    selection.method = selection.method or setting(node, "interpolation_method")
    selection.seed = setting(node, "random_seed") if selection.seed == -1 else selection.seed
    if use_behavior_default:
        selection.behavior = selection.behavior or setting(node, "behavior")
    for name, value in (("object_name", selection.object_name), ("generation_mode", selection.mode),
                        ("interpolation_method", selection.method), ("random_seed", selection.seed)):
        valid_setting(name, value)
    return selection


def mapping(path):
    content = Path(path).read_bytes()
    return PreviewArm(json.loads(content)), hashlib.sha256(content).hexdigest()


def duration(seconds):
    ns = round(seconds * 1_000_000_000)
    sec, nanosec = divmod(ns, 1_000_000_000)
    return Duration(sec=sec, nanosec=nanosec)


def seconds(value):
    if value.sec < 0 or not 0 <= value.nanosec < 1_000_000_000:
        raise ValueError("Invalid non-negative ROS Duration.")
    return value.sec + value.nanosec*1e-9


def vectors(values, minimum, maximum):
    result = np.asarray(values, dtype=float)
    if (result.ndim != 2 or result.shape[1] != 6 or not minimum <= len(result) <= maximum
            or not np.isfinite(result).all()):
        raise ValueError(f"Expected {minimum}–{maximum} finite six-axis vectors.")
    return result


def positions_and_times(trajectory):
    if tuple(trajectory.joint_names) != JOINTS:
        raise ValueError("Raw trajectories must be ordered j1 through j6.")
    if not 2 <= len(trajectory.points) <= MAX_SAMPLES:
        raise ValueError("Trajectory sample count is out of range.")
    times = np.array([seconds(p.time_from_start) for p in trajectory.points])
    if times[0] != 0. or not (np.diff(times) > 0).all() or times[-1] > 120.:
        raise ValueError("Trajectory times must increase from zero and end within 120 seconds.")
    q = vectors([p.positions for p in trajectory.points], 2, MAX_SAMPLES)
    for field in ("velocities", "accelerations", "jerk"):
        vectors([getattr(p, field) for p in trajectory.points], 2, MAX_SAMPLES)
    return q, times


def spin(factory, threads=1):
    rclpy.init()
    node = executor = None
    try:
        node = factory()
        executor = MultiThreadedExecutor(num_threads=threads) if threads > 1 else SingleThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
