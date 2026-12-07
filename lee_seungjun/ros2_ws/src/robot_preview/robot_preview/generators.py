import json
import os
from pathlib import Path
from select import select
import subprocess
from time import perf_counter

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from joint_interpolation import fit_curve
from rclpy.node import Node

from robot_learning_interfaces.msg import JointVector, PostureCandidate, RawPoint, RawTrajectory, Validation
from robot_learning_interfaces.srv import GeneratePosture, GenerateTrajectory, ValidateTrajectory

from .common import (
    EDA, JOINTS, LATEST, MAX_SAMPLES, MAX_WAYPOINTS, RECORD, WORLD_FRAME, bounded,
    configure, duration, mapping, positions_and_times, resolve_selection, setting, spin, vectors,
)

SELECTION_DEFAULTS = ("object_name", "behavior", "generation_mode", "interpolation_method", "random_seed")


class PostureNode(Node):
    def __init__(self):
        super().__init__("posture_generator")
        self.worker = None
        configure(self, (*SELECTION_DEFAULTS, "model_path", "candidate_count"), restart=("model_path",))
        python = self.declare_parameter("ml_python", str(Path.home() / "venvs/ai/bin/python3")).value
        site = self.declare_parameter("ml_site_packages", str(EDA.parent / ".venv/lib/python3.12/site-packages")).value
        self.add_on_set_parameters_callback(self.lock_worker_parameters)
        # Keep Conda libraries and generated ROS types out of the model interpreter.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("CONDA", "ROS_", "AMENT_", "COLCON_", "LD_", "PYTHON"))}
        env.update(PATH="/usr/bin:/bin", PYTHONPATH=os.pathsep.join((str(EDA), site)),
                   OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        script = Path(__file__).with_name("posture_worker.py")
        self.worker = subprocess.Popen([python, str(script), setting(self, "model_path")],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        try:
            self.model_info = self.read_worker(45.)
        except Exception:
            self.close_worker()
            raise
        self.get_logger().info(f"Frozen posture models ready in {self.model_info['load_ms']:.0f} ms")
        self.create_service(GeneratePosture, "generate_posture", self.generate)

    def lock_worker_parameters(self, parameters):
        from rcl_interfaces.msg import SetParametersResult

        restart = any(parameter.name in ("ml_python", "ml_site_packages") for parameter in parameters)
        return SetParametersResult(successful=not restart, reason="Restart to change the model interpreter." if restart else "")

    def read_worker(self, timeout):
        if not select([self.worker.stdout], [], [], timeout)[0]:
            self.close_worker()
            raise RuntimeError("Frozen model worker did not respond within its time budget.")
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError(f"Frozen model worker exited (status {self.worker.poll()}). See launch log.")
        return json.loads(line)

    def generate(self, request, response):
        try:
            selection = resolve_selection(self, request.selection)
            count = bounded(request.candidate_count or setting(self, "candidate_count"), "candidate_count", 1, 512)
            payload = dict(object_name=selection.object_name, behavior=selection.behavior,
                           mode=selection.mode, seed=selection.seed, count=count, initial=list(request.initial))
            # Guard input before JSON serialization so invalid ROS floats receive an explicit error.
            if payload["initial"]:
                vectors([payload["initial"]], 1, 1)
            self.worker.stdin.write(json.dumps(payload, allow_nan=False)+"\n")
            self.worker.stdin.flush()
            result = self.read_worker(10.)
            if not result["ok"]:
                raise ValueError(result["message"])
            response.candidates = [
                PostureCandidate(behavior=row["behavior"], source=row["source"],
                                 posture=JointVector(values=row["raw_position"]),
                                 selected=row["status"] == "selected",
                                 has_cluster=row["kmeans_cluster"] is not None,
                                 kmeans_cluster=row["kmeans_cluster"] if row["kmeans_cluster"] is not None else -1,
                                 gmm_component=row["gmm_component"] if row["gmm_component"] is not None else -1,
                                 log_density=0. if row["negative_log_density"] is None else -row["negative_log_density"],
                                 score=float(row["score"])) for row in result["candidates"]
            ]
            response.selected = [JointVector(values=q) for q in result["selected"]]
            response.reference = JointVector(values=result["reference"])
            response.skipped_behaviors = result["skipped"]
            response.model_version = self.model_info["version"]
            response.model_load_ms = self.model_info["load_ms"]
            response.generation_ms = result["generation_ms"]
            response.success = True
        except (ValueError, RuntimeError, OSError) as error:
            response.message = str(error)
        return response

    def close_worker(self):
        if self.worker and self.worker.poll() is None:
            self.worker.terminate()
            try:
                self.worker.wait(3.)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()

    def destroy_node(self):
        self.close_worker()
        return super().destroy_node()


class TrajectoryNode(Node):
    def __init__(self):
        super().__init__("trajectory_generator")
        configure(self, (*SELECTION_DEFAULTS, "stage_duration", "sample_period"))
        self.create_service(GenerateTrajectory, "generate_trajectory", self.generate)

    def generate(self, request, response):
        started = perf_counter()
        try:
            selection = resolve_selection(self, request.selection)
            points = vectors([p.values for p in request.waypoints], 2, MAX_WAYPOINTS)
            step = bounded(request.sample_period or setting(self, "sample_period"), "sample_period", .001, 60.)
            stage = bounded(request.stage_duration or setting(self, "stage_duration"), "stage_duration", .001, 60.)
            knots = np.asarray(request.knot_times_s) if len(request.knot_times_s) else np.arange(len(points))*stage
            if len(knots) != len(points) or not np.isfinite(knots).all() or knots[0] != 0. or knots[-1] > 120.:
                raise ValueError("Give one knot per waypoint, starting at zero and ending within 120 seconds.")
            if np.ceil(knots[-1]/step) + len(points) > MAX_SAMPLES:
                raise ValueError("Trajectory would exceed the sample budget.")
            curve = fit_curve(selection.method, knots, points)
            times, values = curve.sample(step)
            selection.header.stamp = self.get_clock().now().to_msg()
            selection.header.frame_id = WORLD_FRAME
            response.trajectory = RawTrajectory(
                selection=selection, joint_names=JOINTS, waypoints=request.waypoints,
                points=[RawPoint(time_from_start=duration(t), positions=q, velocities=v, accelerations=a, jerk=j)
                        for t, q, v, a, j in zip(times, *values)],
                model_version=request.model_version, skipped_behaviors=request.skipped_behaviors,
                duration_s=float(times[-1]), start_error=float(np.abs(values[0][0]-points[0]).max()),
                goal_error=float(np.abs(values[0][-1]-points[-1]).max()),
                generation_ms=(perf_counter()-started)*1000,
            )
            positions_and_times(response.trajectory)
            response.success = True
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            response.message = str(error)
        return response


class ValidatorNode(Node):
    def __init__(self):
        super().__init__("trajectory_validator")
        configure(self, ("mapping_path", "validation_enabled"), restart=("mapping_path",))
        self.arm, self.mapping_version = mapping(setting(self, "mapping_path"))
        self.publisher = self.create_publisher(Validation, "validation_result", LATEST)
        self.diagnostics = self.create_publisher(DiagnosticArray, "diagnostics", RECORD)
        self.create_service(ValidateTrajectory, "validate_trajectory", self.validate)

    def validate(self, request, response):
        started = perf_counter()
        trajectory = request.trajectory
        result = Validation(request_id=trajectory.selection.request_id, mapping_version=self.mapping_version)
        result.header.stamp = self.get_clock().now().to_msg()
        result.header.frame_id = WORLD_FRAME
        try:
            q, times = positions_and_times(trajectory)
            result.sample_count = len(times)
            result.geometry_checked = setting(self, "validation_enabled")
            if result.geometry_checked:
                order = [JOINTS.index(name) for name in self.arm.order]
                _, _, limits, overlap, floor = self.arm.inspect(q[:, order])
                result.limits, result.overlap, result.floor = (int(flag.sum()) for flag in (limits, overlap, floor))
                result.valid = not any((result.limits, result.overlap, result.floor))
                result.message = ("Display sample geometry passed." if result.valid
                                  else "Display sample geometry violates assumed limits or clearance.")
            else:
                result.valid = True
                result.message = "Shape/time validated. Display geometry inspection disabled."
        except ValueError as error:
            result.message = str(error)
        result.validation_ms = (perf_counter()-started)*1000
        self.publisher.publish(result)
        status = DiagnosticStatus(
            name="preview/trajectory_validation", hardware_id="assumed_display_chain",
            level=DiagnosticStatus.OK if result.valid and result.geometry_checked else (
                DiagnosticStatus.WARN if result.valid else DiagnosticStatus.ERROR),
            message=result.message, values=[KeyValue(key="mapping_sha256", value=self.mapping_version)],
        )
        self.diagnostics.publish(DiagnosticArray(header=result.header, status=[status]))
        response.result = result
        return response


def posture_main():
    spin(PostureNode)


def trajectory_main():
    spin(TrajectoryNode)


def validator_main():
    spin(ValidatorNode)
