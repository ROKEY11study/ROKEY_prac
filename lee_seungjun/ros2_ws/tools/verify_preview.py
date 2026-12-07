"""Exercise the running preview graph, then emit reproducible measurements."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from gazebo_preview_geometry import NAMES
from geometry_msgs.msg import PoseArray
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from rcl_interfaces.srv import SetParameters
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from robot_learning_interfaces.action import ReplayTrajectory, RunObjectMotion
from robot_learning_interfaces.msg import JointVector, PlaybackState, RawPoint, RawTrajectory, Selection
from robot_learning_interfaces.srv import GeneratePosture, GenerateTrajectory, ValidateTrajectory
from robot_preview.common import EDA, JOINTS, LATEST, OBJECTS, RECORD, SENSOR, WORLD_FRAME, mapping


def fields(message):
    return {name: getattr(message, name) for name in message.get_fields_and_field_types() if name != "header"}


class Probe(Node):
    def __init__(self):
        super().__init__("integration_probe", namespace="preview")
        self.replay = ActionClient(self, ReplayTrajectory, "replay_trajectory")
        self.generate = ActionClient(self, RunObjectMotion, "run_object_motion")
        services = (("pause", Trigger), ("resume", Trigger), ("generate_posture", GeneratePosture),
                    ("generate_trajectory", GenerateTrajectory), ("validate_trajectory", ValidateTrajectory),
                    ("gazebo_replay/set_parameters", SetParameters))
        self.services_by_name = {name: self.create_client(kind, name) for name, kind in services}
        self.status = None
        self.motion = None
        self.pose = None
        self.samples = []
        self.create_subscription(PlaybackState, "playback_status", self.on_status, LATEST)
        self.create_subscription(RawTrajectory, "raw_trajectory", self.on_motion, RECORD)
        self.create_subscription(PoseArray, "gazebo_link_poses", self.on_pose, RECORD)
        self.create_subscription(JointState, "joint_states", self.samples.append, SENSOR)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.arm, _ = mapping(EDA / "gazebo_preview_mapping.json")

    def on_status(self, msg):
        self.status = msg

    def on_motion(self, msg):
        self.motion = msg

    def on_pose(self, msg):
        self.pose = msg

    def delay(self, amount):
        deadline = monotonic()+amount
        while monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=min(.02, max(0., deadline-monotonic())))

    def wait(self, predicate, timeout, name):
        deadline = monotonic()+timeout
        while not predicate():
            if monotonic() >= deadline:
                raise TimeoutError(name)
            rclpy.spin_once(self, timeout_sec=.02)

    def future(self, future, timeout=20.):
        self.wait(future.done, timeout, "ROS future")
        return future.result()

    def call(self, name, message):
        client = self.services_by_name[name]
        assert client.wait_for_service(12.), name
        return self.future(client.call_async(message))

    def submit(self, kind, **kwargs):
        client = self.replay if kind is ReplayTrajectory else self.generate
        assert client.wait_for_server(60.)
        return self.future(client.send_goal_async(kind.Goal(**kwargs)))

    def sequence(self, case, kind, selection, expected=GoalStatus.STATUS_SUCCEEDED, **kwargs):
        self.samples.clear()
        self.motion = self.pose = None
        handle = self.submit(kind, selection=selection, **kwargs)
        assert handle.accepted, case
        outcome = self.future(handle.get_result_async(), 30.)
        assert outcome.status == expected, (case, outcome.status, outcome.result.report.message)
        self.delay(.2)
        row = dict(case=case, status=outcome.status, **fields(outcome.result.report))
        if expected == GoalStatus.STATUS_SUCCEEDED:
            assert row["success"] and row["readback_count"] == 3, row
            assert self.motion is not None and self.pose is not None, row
            assert len(self.samples) > 2 and len(self.pose.poses) == 6
            observed = np.array([sample.header.stamp.sec + sample.header.stamp.nanosec*1e-9 for sample in self.samples])
            assert np.all(np.diff(observed) > 0)
            row.update(joint_messages=len(observed), joint_hz=(len(observed)-1)/(observed[-1]-observed[0]))
            row.update(self.check_tf())
        return row

    def check_tf(self):
        self.wait(lambda: self.tf.can_transform(WORLD_FRAME, "preview_tool_link", Time()), 4., "TF chain")
        q = np.array([self.motion.points[-1].positions])
        expected_centers, expected_quats, *_ = self.arm.inspect(q)
        position_errors, rotation_errors = [], []
        for i, name in enumerate(NAMES):
            transform = self.tf.lookup_transform(WORLD_FRAME, name, Time()).transform
            t, r = transform.translation, transform.rotation
            matrix = Rotation.from_quat([r.x, r.y, r.z, r.w])
            center = np.array([t.x, t.y, t.z]) + matrix.apply(self.arm.offsets[i]/2)
            quat = (matrix*Rotation.from_matrix(self.arm.alignment[i])).as_quat()
            actual = self.pose.poses[i]
            feedback_center = [actual.position.x, actual.position.y, actual.position.z]
            feedback_rotation = Rotation.from_quat(
                [actual.orientation.x, actual.orientation.y, actual.orientation.z, actual.orientation.w])
            position_errors.append(np.linalg.norm(center-feedback_center))
            rotation_errors.append((Rotation.from_quat(quat).inv()*feedback_rotation).magnitude())
            assert np.linalg.norm(center-expected_centers[0, i]) < 1e-5
            assert abs(np.dot(quat, expected_quats[0, i])) > 1-1e-7
        assert max(position_errors) < 5e-5 and max(rotation_errors) < 1e-4
        return dict(tf_pose_error_m=max(position_errors), tf_rotation_error_rad=max(rotation_errors))


def selected(product="계란", mode="knn", method="quintic", seed=42, behavior=""):
    return Selection(object_name=product, mode=mode, method=method, seed=seed, behavior=behavior)


def coordinates(message):
    return np.array([point.positions for point in message.points])


def all_tests(probe):
    egg = selected()
    yield probe.sequence("saved_egg_full_time", ReplayTrajectory, egg)
    archive = EDA / "object_motion_results/trajectory_samples.csv.gz"
    with gzip.open(archive, "rt", encoding="utf-8-sig", newline="") as file:
        q = np.array([[float(row[f"q_{joint}"]) for joint in JOINTS] for row in csv.DictReader(file)
                      if (row["product"], row["mode"], row["method"], row["seed"]) == ("계란", "knn", "quintic", "42")])
    np.testing.assert_array_equal(coordinates(probe.motion), q)
    yield dict(case="saved_egg_matches_original", status="passed", frames_sent=len(q))
    for product in OBJECTS:
        yield probe.sequence(f"saved_{product}_observed", ReplayTrajectory, selected(product, "observed"), playback_rate=2.)

    kwargs = dict(stage_duration=.25, sample_period=.025)
    yield probe.sequence("fresh_egg_seed42_quintic", RunObjectMotion, egg, **kwargs)
    first = coordinates(probe.motion)
    yield probe.sequence("fresh_egg_seed99_quintic", RunObjectMotion, selected(seed=99), **kwargs)
    different = coordinates(probe.motion)
    assert not np.allclose(first[-1], different[-1])
    yield probe.sequence("fresh_egg_seed99_cubic_spline", RunObjectMotion, selected(seed=99, method="cubic_spline"), **kwargs)
    spline = coordinates(probe.motion)
    np.testing.assert_allclose(different[-1], spline[-1], atol=1e-10)
    assert not np.allclose(different, spline)

    yield probe.sequence("single_grasp_start_reference", RunObjectMotion, selected(behavior="상품 파지"), **kwargs)
    reply = probe.call("generate_posture", GeneratePosture.Request(selection=selected(behavior="상품 파지"), candidate_count=64))
    assert reply.success and len(reply.candidates) == 64 and len(reply.selected) == 1
    assert sum(candidate.selected for candidate in reply.candidates) == 1
    assert all(candidate.has_cluster for candidate in reply.candidates)
    assert reply.model_version
    yield dict(case="posture_service_candidates", status="passed", message="64 scored KNN candidates and one selected")

    outcome = probe.call("generate_posture", GeneratePosture.Request(
        selection=selected("감시카메라", behavior="상품 하역")))
    assert not outcome.success
    yield dict(case="unsupported_behavior", status="passed", message=outcome.message)
    yield probe.sequence("unknown_object", RunObjectMotion, selected("존재하지않는객체"), GoalStatus.STATUS_ABORTED)
    yield probe.sequence("invalid_initial_value", RunObjectMotion, egg, GoalStatus.STATUS_ABORTED, initial=[float("nan")]*6)
    points = [JointVector(values=[0.0]*6), JointVector(values=[1.0]*6)]
    result = probe.call("generate_trajectory", GenerateTrajectory.Request(
        selection=egg, waypoints=points, knot_times_s=[0., 0.]))
    assert not result.success
    yield dict(case="non_increasing_knots", status="passed", message=result.message)
    for method in ("linear", "cubic", "quintic", "cubic_spline", "b_spline"):
        result = probe.call("generate_trajectory", GenerateTrajectory.Request(
            selection=selected(method=method), waypoints=points, knot_times_s=[0., .1], sample_period=.02))
        assert result.success and result.trajectory.goal_error < 1e-9, result.message
    yield dict(case="five_interpolation_services", status="passed")
    invalid = RawTrajectory(joint_names=JOINTS, points=[RawPoint(), RawPoint()])
    result = probe.call("validate_trajectory", ValidateTrajectory.Request(trajectory=invalid)).result
    assert not result.valid
    yield dict(case="validator_rejects_invalid_time", status="passed", message=result.message)
    result = probe.call("gazebo_replay/set_parameters", SetParameters.Request(
        parameters=[Parameter("playback_rate", value=-1.).to_parameter_msg()]))
    assert not result.results[0].successful
    yield dict(case="invalid_parameter", status="passed", message=result.results[0].reason)

    handle = probe.submit(ReplayTrajectory, selection=egg, repeat_policy=2)
    assert handle.accepted
    probe.wait(lambda: probe.status is not None and probe.status.state == "PLAYING", 5., "playing")
    second = probe.submit(RunObjectMotion, selection=egg)
    assert not second.accepted
    yield dict(case="overlapping_goal_rejected", status="passed")
    assert probe.call("pause", Trigger.Request()).success
    probe.wait(lambda: probe.status.state == "PAUSED", 3., "paused")
    old = probe.status.frame
    probe.delay(.4)
    assert probe.status.state == "PAUSED" and probe.status.frame == old
    assert probe.call("resume", Trigger.Request()).success
    probe.wait(lambda: probe.status.state == "PLAYING" and probe.status.frame > old, 3., "resumed")
    yield dict(case="pause_resume_continues_same_goal", status="passed")
    canceled = probe.future(handle.cancel_goal_async())
    assert canceled.goals_canceling
    outcome = probe.future(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_CANCELED
    yield dict(case="cancel_active_action", status=outcome.status, **fields(outcome.result.report))
    yield probe.sequence("post_cancel_replay", ReplayTrajectory, egg, playback_rate=4.)
    yield verify_loop(probe)


def verify_loop(probe):
    handle = probe.submit(RunObjectMotion, selection=selected(behavior="상품 파지"),
                          stage_duration=.3, sample_period=.03, repeat_policy=2)
    assert handle.accepted
    probe.wait(lambda: probe.status is not None and probe.status.state == "PLAYING" and probe.status.cycle >= 2,
               8., "second playback cycle")
    assert probe.future(handle.cancel_goal_async()).goals_canceling
    outcome = probe.future(handle.get_result_async())
    assert outcome.status == GoalStatus.STATUS_CANCELED
    return dict(case="loop_delivers_second_cycle", status="passed", **fields(outcome.result.report))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bag-only", action="store_true")
    mode.add_argument("--restart-only", action="store_true")
    mode.add_argument("--loop-only", action="store_true")
    args = parser.parse_args()
    rclpy.init(args=["--ros-args", "-r", "/tf:=/preview/tf", "-r", "/tf_static:=/preview/tf_static"])
    probe = Probe()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        if args.bag_only:
            assert not probe.replay.server_is_ready()
            probe.wait(lambda: probe.motion is not None and probe.pose is not None and len(probe.samples) > 2,
                       30., "recorded messages")
            probe.wait(lambda: probe.status is not None and probe.status.state == "COMPLETE", 25., "recorded completion")
            assert not probe.generate.server_is_ready()
            rows.append(dict(case="bag_recreates_tf_without_action_server", status="passed", **probe.check_tf()))
        elif args.restart_only:
            assert probe.replay.wait_for_server(60.)
            probe.delay(.5)
            assert not probe.samples and probe.motion is None and probe.status is None
            rows.append(dict(case="startup_does_not_replay", status="passed"))
            rows.append(probe.sequence("explicit_replay_after_restart", ReplayTrajectory, selected(), playback_rate=2.))
        elif args.loop_only:
            rows.append(verify_loop(probe))
        else:
            for row in all_tests(probe):
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        filename = ("bag_replay_checks.csv" if args.bag_only else
                    "restart_checks.csv" if args.restart_only else
                    "loop_checks.csv" if args.loop_only else "integration.csv")
        with (args.output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, keys)
            writer.writeheader()
            writer.writerows(rows)
        probe.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
