"""Write the same Episode events to JSON Lines and the ROS recording topic."""
import json
import time

from std_msgs.msg import String


class EpisodeJournal:
    def __init__(self, cell, path):
        self.cell = cell
        self.path = path
        self.events = cell.create_publisher(String, "/cell/episode_events", 30)
        self.logs = []

    def record(self, phase, **fields):
        self.cell.phase = phase
        state = self.cell.samples.get("joints")
        measured = dict(zip(state.name, state.position)) if state else {}
        row = dict(episode=self.cell.index, condition=self.cell.condition, stage=phase,
                   sim_ns=self.cell.get_clock().now().nanoseconds,
                   wall_ns=time.time_ns(), measured_joints_rad=measured, **fields)
        text = json.dumps(row, allow_nan=False)
        self.logs.append(row)
        with self.path.open("a") as stream:
            stream.write(text + "\n")
        self.events.publish(String(data=text))
        self.cell.get_logger().info(
            f"{self.cell.index} {self.cell.condition} {phase} {fields.get('reason', '')}"
        )
        return row
