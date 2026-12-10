"""Compare a single new Episode per condition with archived 10차 outcomes."""
import argparse
import csv
import json
from pathlib import Path

from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory


FIELDS = (
    "condition", "status", "failure", "attached", "lifted", "placed", "ik_solutions",
    "issued_trajectories", "candidate_attempts", "collision_or_constraint", "detected",
)


def episodes(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stages(path, condition, episode_id):
    with path.open() as source:
        events = map(json.loads, source)
        return [event["stage"] for event in events
                if event["condition"] == condition and str(event["episode"]) == episode_id]


def verify_recording(bag, expected_trajectories):
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id="mcap"), ConverterOptions("cdr", "cdr"))
    topics = {"/joint_states": 0, "/cell/issued_trajectory": 0, "/cell/episode_events": 0}
    while reader.has_next():
        topic, packet, _ = reader.read_next()
        if topic not in topics:
            continue
        topics[topic] += 1
        if topic == "/joint_states":
            message = deserialize_message(packet, JointState)
            assert {"j1", "j2", "j3", "j4", "j5", "j6"} <= set(message.name)
        elif topic == "/cell/issued_trajectory":
            message = deserialize_message(packet, JointTrajectory)
            assert tuple(message.joint_names) == ("j1", "j2", "j3", "j4", "j5", "j6")
            assert message.points
        else:
            assert json.loads(deserialize_message(packet, String).data)["stage"]
    assert topics["/joint_states"] > 0
    assert topics["/cell/episode_events"] > 0
    assert topics["/cell/issued_trajectory"] == expected_trajectories, topics
    return topics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("phase10_reference", type=Path)
    args = parser.parse_args()
    trajectories = 0
    for condition in ("oracle", "geometry", "ml"):
        offset = 1 if condition == "ml" else 0
        reference = episodes(args.phase10_reference / f"{condition}_{offset}_results.csv")[0]
        actual, = episodes(args.actual / f"{condition}_0_results.csv")
        differences = {key: (reference[key], actual[key]) for key in FIELDS if actual[key] != reference[key]}
        assert not differences, (condition, differences)
        event_file = f"{condition}_events.jsonl"
        assert stages(args.actual / event_file, condition, actual["episode"]) == stages(
            args.phase10_reference / event_file, condition, reference["episode"]
        ), condition
        trajectories += int(actual["issued_trajectories"])
        print(f"{condition}: {actual['status']}, {actual['failure'] or 'verified placement'}")
    print(json.dumps(verify_recording(args.actual / "bag", trajectories), sort_keys=True))


if __name__ == "__main__":
    main()
