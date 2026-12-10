"""Expose simulation episode controls to ROS 2 clients alongside the Gazebo GUI."""
from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess
from time import monotonic

from ament_index_python.packages import get_package_prefix
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger


class TaskServices(Node):
    def __init__(self):
        super().__init__("suction_task_services")
        self.output = Path(self.declare_parameter("output", "suction_tasks").value).resolve()
        self.enable_ml = self.declare_parameter("enable_ml", False).value
        self.episode = Path(get_package_prefix("suction_sim")) / "lib/suction_sim/episode"
        self.job = None
        self.deadline = 0.
        self.create_timer(1., self.poll_job)
        for name, condition, mode, count in (
            ("run_oracle", "oracle", "fixed", 1),
            ("run_geometry", "geometry", "fixed", 1),
            ("run_ml", "ml", "fixed", 1),
            ("run_current", "geometry", "current", 1),
            ("run_ml_current", "ml", "current", 1),
            ("run_ml_localization", "ml_localization", "current", 1),
            ("run_randomized", "geometry", "randomized", 3),
            ("run_continuous", "geometry", "current", 3),
        ):
            self.create_service(Trigger, f"/cell/{name}", self.endpoint(condition, mode, count))

    def endpoint(self, condition, mode, count):
        def start(_request, response):
            if condition.startswith("ml") and not self.enable_ml:
                response.message = "Start the cell with the frozen ML worker enabled."
                return response
            if self.job is not None and self.job.poll() is None:
                response.message = "A cell task is already running."
                return response
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            directory = self.output / f"{stamp}-{condition}-{mode}"
            command = [str(self.episode), condition, str(directory), "--mode", mode, "--episodes", str(count)]
            if mode == "randomized":
                command.extend(("--objects", "3"))
            try:
                directory.mkdir(parents=True, exist_ok=False)
                with (directory / "episode.log").open("w") as log:
                    self.job = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            except OSError as error:
                response.message = str(error)
                return response
            self.deadline = monotonic() + count * 95 + 35
            response.success = True
            response.message = str(directory)
            return response
        return start

    def poll_job(self):
        if self.job is None:
            return
        if self.job.poll() is not None:
            self.get_logger().info(f"Episode runner exited with code {self.job.returncode}")
            self.job = None
        elif monotonic() > self.deadline:
            self.stop_job()

    def stop_job(self):
        if self.job is not None and self.job.poll() is None:
            self.job.send_signal(signal.SIGINT)
            try:
                self.job.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                self.job.kill()
                self.job.wait()


def main():
    rclpy.init()
    node = TaskServices()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop_job()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
