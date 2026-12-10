#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/suction_env.sh"
suction_source_install
ml_args=()
if [[ -n "${SUCTION_MANIFEST:-}" ]]; then
  worker="${SUCTION_WORKER:-$suction_workspace/../robot_eda/aihub_phase10_worker.py}"
  ml_args=(enable_ml:=true "manifest:=$(realpath "$SUCTION_MANIFEST")" "worker:=$(realpath "$worker")"
    "worker_python:=${SUCTION_WORKER_PYTHON:-python3}" "worker_pythonpath:=${SUCTION_WORKER_PYTHONPATH:-}")
fi
exec ros2 launch suction_sim cell.launch.py perception:=true task_services:=true "${ml_args[@]}" "$@"
