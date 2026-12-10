#!/usr/bin/env bash
# Source from the cell launch and benchmark entry points.
suction_tools_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
suction_workspace="$(dirname -- "$suction_tools_dir")"
suction_build_root="${SUCTION_BUILD_ROOT:-$suction_workspace}"
suction_install="${SUCTION_INSTALL:-$suction_build_root/install}"
source "${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION="${GZ_PARTITION:-rokey_phase11_cell}"

suction_source_install() {
  if [[ ! -f "$suction_install/setup.bash" ]]; then
    echo "Build the cell first with $suction_tools_dir/setup_ros2.sh" >&2
    return 2
  fi
  source "$suction_install/setup.bash"
}
