#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/suction_env.sh"
if [[ "${1:-}" == "--install-deps" ]]; then
  rosdep install --from-paths "$suction_workspace/src/suction_sim" --ignore-src --rosdistro jazzy -y
  shift
fi
colcon --log-base "$suction_build_root/log" build --base-paths "$suction_workspace/src" \
  --packages-select suction_sim --build-base "$suction_build_root/build" \
  --install-base "$suction_install" "$@"
