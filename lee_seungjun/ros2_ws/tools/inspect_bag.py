"""Check timestamps and topic coverage in a recorded preview bag."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--storage", default="mcap")
    args = parser.parse_args()
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=args.storage),
                rosbag2_py.ConverterOptions("", ""))
    topics = {item.name: item.type for item in reader.get_all_topics_and_types()}
    expected = {f"/preview/{topic}" for topic in (
        "selected_object", "raw_trajectory", "generated_trajectory", "joint_states", "gazebo_link_poses",
        "validation_result", "diagnostics", "playback_status", "playback_result", "tf", "tf_static",
        "robot_description", "markers",
    )}
    assert expected == set(topics), sorted(expected.symmetric_difference(topics))
    types = {topic: get_message(kind) for topic, kind in topics.items()}
    counts, first, last, stamps = Counter(), {}, {}, {}
    while reader.has_next():
        topic, data, received = reader.read_next()
        assert received >= last.get(topic, 0), topic
        first.setdefault(topic, received)
        last[topic] = received
        counts[topic] += 1
        message = deserialize_message(data, types[topic])
        header = getattr(message, "header", None)
        if topic == "/preview/tf":
            header = message.transforms[0].header
        if header is not None:
            stamp = header.stamp.sec*1_000_000_000+header.stamp.nanosec
            assert stamp >= stamps.get(topic, 0), topic
            stamps[topic] = stamp
    assert all(counts[topic] > 0 for topic in expected)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["topic", "type", "messages", "first_record_ns", "last_record_ns"])
        writer.writerows((topic, topics[topic], counts[topic], first[topic], last[topic]) for topic in sorted(expected))


if __name__ == "__main__":
    main()
