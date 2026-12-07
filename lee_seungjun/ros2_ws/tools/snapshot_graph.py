"""Export the discovered preview endpoints as a Graphviz diagram."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import rclpy
from rclpy.action.graph import (
    get_action_client_names_and_types_by_node, get_action_names_and_types, get_action_server_names_and_types_by_node,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rclpy.init()
    observer = rclpy.create_node("preview_graph_observer")
    try:
        deadline = monotonic()+20.
        while True:
            nodes = sorted((name, ns) for name, ns in observer.get_node_names_and_namespaces() if ns == "/preview")
            action_names = {name for name, _ in get_action_names_and_types(observer)}
            service_names = {name for name, _ in observer.get_service_names_and_types()}
            required = {"gazebo_replay", "posture_generator", "trajectory_generator",
                        "trajectory_validator", "robot_state_publisher"}
            if (required <= {name for name, _ in nodes}
                    and {"/preview/replay_trajectory", "/preview/run_object_motion"} <= action_names
                    and {"/preview/generate_posture", "/preview/generate_trajectory",
                         "/preview/validate_trajectory"} <= service_names):
                break
            if monotonic() >= deadline:
                raise TimeoutError("Preview nodes did not appear in the ROS graph.")
            rclpy.spin_once(observer, timeout_sec=.1)

        write = ['digraph preview {', 'rankdir=LR;', 'node [fontname="sans"];']
        endpoints = defaultdict(set)

        def collect(items, kind, full, incoming):
            for name, _ in items:
                if not name.startswith("/preview/") or name.count("/") != 2:
                    continue
                endpoints[kind, name].add((full, incoming))

        for name, ns in nodes:
            full = f"{ns}/{name}"
            write.append(f"{json.dumps(full)} [shape=ellipse];")
            collect(observer.get_publisher_names_and_types_by_node(name, ns), "topic", full, False)
            collect(observer.get_subscriber_names_and_types_by_node(name, ns), "topic", full, True)
            collect(observer.get_service_names_and_types_by_node(name, ns), "service", full, True)
            collect(observer.get_client_names_and_types_by_node(name, ns), "service", full, False)
            collect(get_action_server_names_and_types_by_node(observer, name, ns), "action", full, True)
            collect(get_action_client_names_and_types_by_node(observer, name, ns), "action", full, False)
        shapes = {"topic": "box", "service": "diamond", "action": "hexagon"}
        for (kind, name), edges in sorted(endpoints.items()):
            label = json.dumps(f"{name}\n{kind}")
            write.append(f"{label} [shape={shapes[kind]}];")
            for node, incoming in sorted(edges):
                pair = (label, json.dumps(node)) if incoming else (json.dumps(node), label)
                write.append(f"{pair[0]} -> {pair[1]};")
        write.append("}")
        args.output.write_text("\n".join(write)+"\n")
    finally:
        observer.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
