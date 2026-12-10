#!/usr/bin/env bash
# Run the three fixed simulator comparisons on one headless Jazzy cell.
set -e
if (( $# != 3 )); then
  echo "Usage: run_suction_comparison.sh <colcon-install> <results-dir> <episodes-per-condition>" >&2
  exit 2
fi
install_dir=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
episodes=$3
if ! [[ "$episodes" =~ ^([1-9]|[12][0-9]|30)$ ]]; then
  echo "Episode count must be 1–30" >&2
  exit 2
fi
if (( $(df --output=avail -B1 "$out" | tail -n 1) < 55*1024*1024*1024 )); then
  echo "SSD space is insufficient for recordings and the 50 GiB reserve." >&2
  exit 2
fi
if [[ -e "$out/bag" ]]; then
  echo "Choose an empty output directory to preserve the previous bag." >&2
  exit 2
fi
source "${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
source "$install_dir/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-73}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION=${GZ_PARTITION:-rokey_phase10_cell}
timeout --signal=INT 12m ros2 bag record -s mcap --storage-preset-profile zstd_fast --use-sim-time -o "$out/bag"   /clock /joint_states /tf /tf_static /product_camera/image_raw /product_camera/depth/image_raw   /product_camera/camera_info /robot_camera/image_raw /cell/perception /cell/candidates_markers   /cell/contact /cell/suction/request /cell/suction/target /cell/suction/state /cell/object/sample_a/pose   /cell/issued_trajectory /arm_controller/follow_joint_trajectory/_action/status   /cell/episode_events /cell/tcp_path_markers >"$out/bag_record.log" 2>&1 &
bag_job=$!
trap 'kill -INT "$bag_job" 2>/dev/null || true; wait "$bag_job" 2>/dev/null || true' EXIT
sleep 2
for condition in oracle geometry ml; do
  if (( $(df --output=avail -B1 "$out" | tail -n 1) < 52*1024*1024*1024 )); then
    echo "Recording reserve reached before $condition." >&2
    exit 1
  fi
  timeout --signal=INT "$(( episodes*75 + 30 ))"s ros2 run suction_sim episode "$condition" "$out"     --episodes "$episodes" >"$out/$condition.log" 2>&1
  if [[ "$condition" == oracle ]]; then
    python3 - "$out/oracle_0_results.csv" <<'PY'
import csv,sys
with open(sys.argv[1]) as f:
    if not any(row["status"]=="success" for row in csv.DictReader(f)):
        raise SystemExit("The Oracle baseline did not complete a verified placement.")
PY
  fi
done
