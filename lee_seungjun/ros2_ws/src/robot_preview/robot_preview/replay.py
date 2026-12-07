import csv
import gzip
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter, sleep
from uuid import uuid4

import numpy as np
import rclpy
from gazebo_preview import Gazebo
from gazebo_preview_geometry import world_file
from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from robot_learning_interfaces.action import ReplayTrajectory, RunObjectMotion
from robot_learning_interfaces.msg import JointVector, PlaybackReport, PlaybackState, RawPoint, RawTrajectory, Selection
from robot_learning_interfaces.srv import GeneratePosture, GenerateTrajectory, ValidateTrajectory

from .common import (
    EDA, JOINTS, LATEST, RECORD, SENSOR, WORLD_FRAME, bounded, configure, duration, mapping,
    positions_and_times, resolve_selection, setting, spin,
)
from .generators import SELECTION_DEFAULTS


class Canceled(Exception):
    pass


class Archive:
    """Index existing positions and derivatives without resampling."""
    def __init__(self, directory):
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if run["dataset"] != "AI Hub 71713":
            raise ValueError("Expected a saved AI Hub 71713 trajectory archive.")
        path = directory / "trajectory_samples.csv.gz"
        self.version = hashlib.sha256(path.read_bytes()).hexdigest()
        self.stage_duration = run["seconds_per_stage"]
        self.rows = defaultdict(list)
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = (row["product"], row["mode"], row["method"], int(row["seed"]))
                self.rows[key].append((float(row["t"]), *[
                    [float(row[f"{tag}_{joint}"]) for joint in JOINTS] for tag in ("q", "v", "a", "jerk")
                ]))
        if not self.rows:
            raise ValueError("Saved archive is empty.")

    def trajectory(self, selection):
        key = (selection.object_name, selection.mode, selection.method, selection.seed)
        if selection.behavior:
            raise ValueError("Replay selects a full archived sequence. Use run_object_motion for a specific behavior.")
        if key not in self.rows:
            raise ValueError(f"No saved trajectory for {key}.")
        rows = self.rows[key]
        return RawTrajectory(
            selection=selection, joint_names=JOINTS, model_version=self.version,
            points=[RawPoint(time_from_start=duration(t), positions=q, velocities=v, accelerations=a, jerk=j)
                    for t, q, v, a, j in rows],
            waypoints=[JointVector(values=q) for t, q, *_ in rows
                       if abs(t/self.stage_duration-round(t/self.stage_duration)) < 1e-9],
            duration_s=rows[-1][0],
        )


class ReplayNode(Node):
    def __init__(self):
        super().__init__("gazebo_replay")
        configure(self, (*SELECTION_DEFAULTS, "candidate_count", "stage_duration", "sample_period",
                         "mapping_path", "playback_rate", "loop"), restart=("mapping_path",))
        self.arm, self.mapping_version = mapping(setting(self, "mapping_path"))
        self.order = [JOINTS.index(q) for q in self.arm.order]
        self.archive = Archive(Path(self.declare_parameter("archive_path", str(EDA / "object_motion_results")).value))
        output = Path(self.declare_parameter("output_dir", "/tmp/rokey-ros-preview").value)
        output.mkdir(parents=True, exist_ok=True)
        gui = self.declare_parameter("gui", True).value
        self.add_on_set_parameters_callback(self.lock_paths)
        os.environ["GZ_PARTITION"] = f"rokey-ros-preview-{os.getpid()}"
        world = output / "preview_world.sdf"
        world_file(self.arm, world, "ogre")
        self.gazebo = Gazebo(output, world, gui, False, True)
        try:
            first_q = next(iter(self.archive.rows.values()))[0][1]
            centers, rotations, *_ = self.arm.inspect(np.asarray([first_q])[:, self.order])
            self.gazebo.wait_ready(centers[0], rotations[0])
        except Exception:
            self.gazebo.close()
            raise

        self.lock = Lock()
        self.busy = self.paused = self.playing = False
        self.group = ReentrantCallbackGroup()
        self.posture = self.create_client(GeneratePosture, "generate_posture", callback_group=self.group)
        self.trajectory = self.create_client(GenerateTrajectory, "generate_trajectory", callback_group=self.group)
        self.validator = self.create_client(ValidateTrajectory, "validate_trajectory", callback_group=self.group)
        self.raw = self.create_publisher(RawTrajectory, "raw_trajectory", RECORD)
        self.viz = self.create_publisher(JointTrajectory, "generated_trajectory", RECORD)
        self.joints = self.create_publisher(JointState, "joint_states", SENSOR)
        self.observed = self.create_publisher(PoseArray, "gazebo_link_poses", RECORD)
        self.selections = self.create_publisher(Selection, "selected_object", LATEST)
        self.status = self.create_publisher(PlaybackState, "playback_status", LATEST)
        self.results = self.create_publisher(PlaybackReport, "playback_result", RECORD)
        self.markers = self.create_publisher(MarkerArray, "markers", LATEST)
        self.create_service(Trigger, "pause", lambda req, out: self.toggle_pause(out, True), callback_group=self.group)
        self.create_service(Trigger, "resume", lambda req, out: self.toggle_pause(out, False), callback_group=self.group)
        self.actions = [
            ActionServer(self, kind, name, lambda handle, kind=kind: self.execute(handle, kind),
                         callback_group=self.group, goal_callback=self.reserve, cancel_callback=self.cancel)
            for kind, name in ((RunObjectMotion, "run_object_motion"), (ReplayTrajectory, "replay_trajectory"))
        ]
        self.get_logger().info(f"Gazebo pose service ready. Log at {self.gazebo.log}")

    def lock_paths(self, parameters):
        from rcl_interfaces.msg import SetParametersResult

        changed = any(p.name in ("archive_path", "output_dir", "gui") for p in parameters)
        return SetParametersResult(successful=not changed, reason="Archive, output and GUI require restart." if changed else "")

    def reserve(self, request):
        with self.lock:
            if self.busy or self.gazebo.process.poll() is not None:
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def toggle_pause(self, response, paused):
        with self.lock:
            response.success = self.playing and self.paused != paused
            if response.success:
                self.paused = paused
            response.message = ("Paused." if paused else "Resumed.") if response.success else "No applicable playback transition."
        return response

    @staticmethod
    def cancel(_handle):
        return CancelResponse.ACCEPT

    @staticmethod
    def check_active(handle):
        if handle.is_cancel_requested or not rclpy.ok():
            raise Canceled()

    def call(self, client, request, handle, timeout=12.):
        deadline = monotonic()+timeout
        while not client.service_is_ready():
            self.check_active(handle)
            if monotonic() >= deadline:
                raise RuntimeError(f"Service unavailable: {client.srv_name}")
            sleep(.02)
        future = client.call_async(request)
        try:
            while not future.done():
                self.check_active(handle)
                if monotonic() >= deadline:
                    raise RuntimeError(f"Service request timed out: {client.srv_name}")
                sleep(.002)
            return future.result()
        finally:
            if not future.done():
                client.remove_pending_request(future)

    def report_status(self, handle, kind, selection, phase, *, index=0, size=0, cycle=0, elapsed=0., message=""):
        status = PlaybackState(request_id=selection.request_id, state=phase, message=message,
                               frame=index, frame_count=size, cycle=cycle, elapsed_s=elapsed,
                               progress=index/max(size-1, 1))
        status.header.stamp = self.get_clock().now().to_msg()
        status.header.frame_id = WORLD_FRAME
        self.status.publish(status)
        if phase not in ("COMPLETE", "CANCELED", "ABORTED") and rclpy.ok():
            handle.publish_feedback(kind.Feedback(status=status))

    def generate(self, handle, selection, report):
        request = handle.request
        posture = self.call(self.posture, GeneratePosture.Request(
            selection=selection, initial=request.initial,
            candidate_count=request.candidate_count or setting(self, "candidate_count")), handle)
        if not posture.success:
            raise ValueError(posture.message)
        report.model_load_ms, report.posture_ms = posture.model_load_ms, posture.generation_ms
        path = list(posture.selected)
        if len(request.initial) or len(path) == 1:
            path.insert(0, posture.reference)
        generated = self.call(self.trajectory, GenerateTrajectory.Request(
            selection=selection, waypoints=path, model_version=posture.model_version,
            stage_duration=request.stage_duration or setting(self, "stage_duration"),
            sample_period=request.sample_period or setting(self, "sample_period"),
            skipped_behaviors=posture.skipped_behaviors), handle)
        if not generated.success:
            raise ValueError(generated.message)
        report.generation_ms = generated.trajectory.generation_ms
        return generated.trajectory

    def execute(self, handle, kind):
        began = perf_counter()
        result = kind.Result()
        report = result.report
        selection = handle.request.selection
        selection.request_id = uuid4().hex
        try:
            selection.source = "saved" if kind is ReplayTrajectory else "frozen_models"
            resolve_selection(self, selection, use_behavior_default=kind is RunObjectMotion)
            rate = bounded(handle.request.playback_rate or setting(self, "playback_rate"), "playback_rate", .05, 8.)
            policy = handle.request.repeat_policy
            if policy not in (0, 1, 2):
                raise ValueError("Use repeat policy 0 (default), 1 (once), or 2 (loop).")
            loop = policy == 2 or (policy == 0 and setting(self, "loop"))
            selection.header.stamp = self.get_clock().now().to_msg()
            selection.header.frame_id = WORLD_FRAME
            self.selections.publish(selection)
            self.report_status(handle, kind, selection, "PREPARING")
            trajectory = self.archive.trajectory(selection) if kind is ReplayTrajectory else self.generate(handle, selection, report)
            checked = self.call(self.validator, ValidateTrajectory.Request(trajectory=trajectory), handle).result
            if not checked.valid or checked.mapping_version != self.mapping_version:
                raise ValueError(checked.message if not checked.valid else "Validator and replay mapping revisions differ.")
            report.validation_ms = checked.validation_ms
            report.services_roundtrip_ms = (perf_counter()-began)*1000
            q, times = positions_and_times(trajectory)
            self.publish_trajectory(trajectory, q, report)
            self.add_markers(q, trajectory.waypoints)
            report.duration_s = float(times[-1])
            self.play(handle, kind, selection, q, times, rate, loop, report, began)
            self.check_active(handle)
            report.success, report.message = True, "Gazebo display playback and pose readback completed."
            handle.succeed()
            self.report_status(handle, kind, selection, "COMPLETE", index=len(times)-1, size=len(times),
                               elapsed=report.active_playback_s, message=report.message)
        except Canceled:
            report.message = "Canceled. The last displayed pose is retained."
            if rclpy.ok():
                handle.canceled()
                self.report_status(handle, kind, selection, "CANCELED", message=report.message)
        except Exception as error:
            report.message = str(error)
            if rclpy.ok():
                handle.abort()
                self.report_status(handle, kind, selection, "ABORTED", message=report.message)
            self.get_logger().warning(report.message)
        finally:
            if rclpy.ok():
                report.request_id = selection.request_id
                report.header = self.status_header()
                self.results.publish(report)
            with self.lock:
                self.busy = self.paused = self.playing = False
        return result

    def publish_trajectory(self, raw, q, report):
        scale = self.arm.unit_scale*self.arm.directions
        translated = JointTrajectory(header=raw.selection.header, joint_names=self.arm.order)
        translated.points = [
            JointTrajectoryPoint(time_from_start=item.time_from_start, positions=q_i[self.order]*scale+self.arm.zero,
                                 velocities=np.asarray(item.velocities)[self.order]*scale,
                                 accelerations=np.asarray(item.accelerations)[self.order]*scale)
            for item, q_i in zip(raw.points, q)
        ]
        started = perf_counter()
        report.trajectory_bytes = len(serialize_message(raw))+len(serialize_message(translated))
        report.serialization_ms = (perf_counter()-started)*1000
        self.raw.publish(raw)
        self.viz.publish(translated)

    def add_markers(self, q, waypoints):
        _, points, _, _ = self.arm.frames(q[:, self.order])
        header = self.status_header()
        path = Marker(header=header, ns="tip_path", id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        path.pose.orientation.w = 1.
        path.scale.x, path.color.b, path.color.g, path.color.a = .008, 1., .7, 1.
        path.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in points[:, -1]]
        markers = [Marker(action=Marker.DELETEALL), path]
        for i, waypoint in enumerate(waypoints):
            _, locations, _, _ = self.arm.frames(np.asarray([waypoint.values])[:, self.order])
            x, y, z = locations[0, -1]
            marker = Marker(header=header, ns="waypoints", id=i, type=Marker.SPHERE, action=Marker.ADD)
            marker.pose.position = Point(x=float(x), y=float(y), z=float(z))
            marker.pose.orientation.w = 1.
            marker.scale.x = marker.scale.y = marker.scale.z = .035
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = (
                (.15, .95, .2, 1.) if i == 0 else (.95, .25, .12, 1.) if i == len(waypoints)-1 else (.8, .7, .12, 1.))
            markers.append(marker)
        markers[0].header = header
        self.markers.publish(MarkerArray(markers=markers))

    def status_header(self):
        from std_msgs.msg import Header
        return Header(stamp=self.get_clock().now().to_msg(), frame_id=WORLD_FRAME)

    def play(self, handle, kind, selection, q, times, rate, loop, report, request_started):
        q = q[:, self.order]
        rad = q*self.arm.unit_scale*self.arm.directions+self.arm.zero
        centers, rotations, *_ = self.arm.inspect(q)
        with self.lock:
            self.playing = True
        cycle = 0
        while True:
            cycle += 1
            began = monotonic()
            paused_total = 0.
            last_send = 0.
            for i, t in enumerate(times):
                # Keep original samples. Simulator request delays appear as timing error.
                while True:
                    self.check_active(handle)
                    if self.paused:
                        paused_at = monotonic()
                        self.report_status(handle, kind, selection, "PAUSED", index=max(i-1, 0), size=len(times), cycle=cycle)
                        while self.paused:
                            self.check_active(handle)
                            sleep(.01)
                        paused_total += monotonic()-paused_at
                    wait = began+paused_total+t/rate-monotonic()
                    if wait <= 0:
                        break
                    sleep(min(.01, wait))
                if not self.gazebo.publish_visuals(centers[i], rotations[i], timeout=200, attempts=3):
                    raise RuntimeError(f"Gazebo did not acknowledge frame {i}. See {self.gazebo.log}.")
                if report.frames_sent == 0:
                    report.start_latency_ms = (perf_counter()-request_started)*1000
                report.frames_sent += 1
                elapsed = monotonic()-began-paused_total
                velocity = np.zeros(6) if i == 0 else (rad[i]-rad[i-1])/(t-times[i-1])*rate
                self.joints.publish(JointState(header=self.status_header(), name=self.arm.order,
                                               position=rad[i], velocity=velocity))
                if i in (0, len(times)//2, len(times)-1):
                    self.readback(centers[i], rotations[i], report)
                if i in (0, len(times)-1) or elapsed-last_send >= .1:
                    self.report_status(handle, kind, selection, "PLAYING", index=i, size=len(times),
                                       cycle=cycle, elapsed=elapsed)
                    last_send = elapsed
                report.active_playback_s = elapsed
                report.playback_error_s = elapsed-t/rate
            if not loop:
                break

    def readback(self, centers, rotations, report):
        error, angle, actual, quats = self.gazebo.wait_positions(centers, rotations, timeout=2., return_observed=True)
        report.max_pose_error_m = max(report.max_pose_error_m, error)
        report.max_rotation_error_rad = max(report.max_rotation_error_rad, angle)
        report.readback_count += 1
        self.observed.publish(PoseArray(header=self.status_header(), poses=[
            Pose(position=Point(x=float(x), y=float(y), z=float(z)),
                 orientation=Quaternion(x=float(qx), y=float(qy), z=float(qz), w=float(qw)))
            for (x, y, z), (qx, qy, qz, qw) in zip(actual, quats)
        ]))

    def destroy_node(self):
        for action in self.actions:
            action.destroy()
        self.gazebo.close()
        return super().destroy_node()


def main():
    spin(ReplayNode, threads=4)
