"""Run paired fixed, randomized and externally repositioned Gazebo trials."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

from suction_sim.dynamic_episode import OBJECTS, random_layout
from suction_sim.motion import pose


RESET = (
    "gz", "service", "-s", "/world/suction_cell/control", "--reqtype", "gz.msgs.WorldControl",
    "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", "reset: {all: true}",
)
CASES = (
    ("geometry", "current"), ("oracle", "fixed"), ("oracle", "randomized"),
    ("geometry", "fixed"), ("geometry", "randomized"),
    ("ml", "fixed"), ("ml", "randomized"), ("ml", "current"),
)
OPTIONAL_CASES = (("ml_localization", "current"), ("ml_localization", "randomized"))


def reset_world(directory):
    directory.mkdir()
    start = time.monotonic()
    with (directory / "reset.log").open("w") as log:
        response = subprocess.run(RESET, capture_output=True, text=True, timeout=8)
        log.write(response.stdout + response.stderr)
        accepted = response.returncode == 0 and "data: true" in response.stdout
        if accepted:
            smoke = subprocess.run(
                ["ros2", "run", "suction_sim", "smoke", str(directory), "--timeout", "22"],
                stdout=log, stderr=subprocess.STDOUT, timeout=30,
            ).returncode == 0
        else:
            smoke = False
    return {"reset_accepted": accepted, "recovered": smoke, "wall_seconds": time.monotonic() - start}


def place_current(seed, number):
    """Emulate an external GUI edit before launching Current mode."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, number]))
    x, y = (.53, -.045) + rng.uniform(-.018, .018, 2)
    yaw = rng.uniform(-.62, .62)
    position = [float(x), float(y), .497]
    quaternion = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
    node = Node("benchmark_gui_placement")
    try:
        client = node.create_client(SetEntityPose, "/world/suction_cell/set_pose")
        if not client.wait_for_service(timeout_sec=6):
            raise RuntimeError("the Gazebo placement service is unavailable")
        request = SetEntityPose.Request()
        request.entity.name, request.entity.type = OBJECTS[0], request.entity.MODEL
        request.pose = pose(position, quaternion)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=6)
        if not future.done() or not future.result().success:
            raise RuntimeError("Gazebo did not accept the external placement")
        return {"entity": OBJECTS[0], "world_xyz": position, "yaw_rad": yaw}
    finally:
        node.destroy_node()


def episode(directory, condition, mode, seed, number):
    start = time.monotonic()
    command = [
        "ros2", "run", "suction_sim", "episode", condition, str(directory), "--mode", mode,
        "--seed", str(seed), "--offset", str(number - 1),
    ]
    if mode == "randomized":
        command += ["--objects", "3"]
    with (directory / "episode.log").open("w") as log:
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=110).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    if code == 0:
        # The runner writes JSON to stdout and writes events separately for each run.
        log_text = (directory / "episode.log").read_text()
        row = json.loads(log_text[log_text.index("[\n"):])[0]
        logs = [json.loads(line) for line in (directory / f"{condition}_events.jsonl").read_text().splitlines()]
        if mode == "fixed" and condition == "geometry":
            row["detected"] = any(log.get("source") == "geometric" or log.get("source") == "source_depth"
                                  for log in logs) or row["candidate_attempts"] > 0
        if mode == "fixed" and condition == "oracle":
            row["detected"] = None
        samples = [log["inference_latency_ms"] for log in logs if "inference_latency_ms" in log]
        if samples:
            row["inference_p50_ms"] = statistics.median(samples)
        return row
    return {"status": "failed", "failure": f"runner_exit:{code}", "wall_seconds": time.monotonic() - start}


def distribution(values):
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None}
    return {"n": len(values), "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def write_results(path, rows):
    (path / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (path / "results.csv").open("w", newline="") as target:
        fields = sorted(set().union(*(row.keys() for row in rows)))
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    summary = []
    for condition, mode in (*CASES, *OPTIONAL_CASES):
        group = [r for r in rows if (r["condition"], r["mode"]) == (condition, mode)]
        if not group:
            continue
        entry = dict(condition=condition, mode=mode, episodes=len(group),
                     successes=sum(r["status"] == "success" for r in group),
                     failures=dict(Counter(r["failure"] for r in group if r["failure"])))
        for key in ("detected", "attached", "lifted", "placed", "collision_or_constraint", "recovered"):
            entry[key] = distribution([int(r[key]) for r in group if r.get(key) is not None])
        for key in ("wall_seconds", "inference_p50_ms", "planning_p50_ms", "candidate_attempts"):
            entry[key] = distribution([r[key] for r in group if r.get(key) is not None])
        for key in ("position_errors_m", "yaw_errors_deg"):
            entry[key] = distribution([x for r in group for x in r.get(key, [])])
        summary.append(entry)
    (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, choices=range(1, 31), default=3, metavar="1–30")
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--case", action="append", choices=[f"{a}:{b}" for a, b in (*CASES, *OPTIONAL_CASES)])
    args = parser.parse_args()
    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    cases = CASES if not args.case else [tuple(entry.split(":")) for entry in args.case]
    rows = []
    rclpy.init()
    try:
        for condition, mode in cases:
            for number in range(1, args.episodes + 1):
                if shutil.disk_usage(path).free < 50 * 1024**3:
                    raise RuntimeError("the output filesystem reached the 50 GiB reserve")
                directory = path / f"{condition}-{mode}-{number:02d}"
                reset = reset_world(directory)
                row = {"condition": condition, "mode": mode, "episode": number, "seed": args.seed,
                       "recovered": reset["recovered"], "reset_wall_seconds": reset["wall_seconds"]}
                try:
                    if not reset["recovered"]:
                        raise RuntimeError("native_reset_recovery_failed")
                    if mode == "current":
                        row["fixture"] = place_current(args.seed, number)
                    elif mode == "randomized":
                        row["fixture"] = list(random_layout(args.seed, number, 3))
                    row.update(episode(directory, condition, mode, args.seed, number))
                except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as error:
                    row.update(status="failed", failure=str(error))
                rows.append(row)
                write_results(path, rows)
                print(f"{condition:8} {mode:10} {number:02d}  {row['status']} {row.get('failure', '')}", flush=True)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
