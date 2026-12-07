#!/usr/bin/env bash
set -euo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime=${ROKEY_GAZEBO_RUNTIME:-"$HOME/.local/share/rokey-object-motion"}
if [[ ! -x "$runtime/micromamba" || ! -x "$runtime/gazebo-harmonic/bin/ros2" ]]; then
    printf 'Jazzy/Harmonic environment is missing at %s\n' "$runtime" >&2
    exit 1
fi
export MAMBA_ROOT_PREFIX="$runtime/mamba"
export ROKEY_PREVIEW_REPO=$(dirname "$workspace")
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
if [[ ${1:-} == build ]]; then
    shift
    cd "$workspace"
    exec "$runtime/micromamba" run -p "$runtime/gazebo-harmonic"         colcon build --base-paths src --parallel-workers 2 --cmake-args         "-DCMAKE_PREFIX_PATH=$runtime/gazebo-harmonic" "$@"
fi
if [[ ! -f "$workspace/install/local_setup.bash" ]]; then
    printf 'Run %s build first.\n' "$0" >&2
    exit 1
fi
exec "$runtime/micromamba" run -p "$runtime/gazebo-harmonic" bash --noprofile --norc -c '
    source "$1/install/local_setup.bash"
    shift
    export PYTHONPATH="$ROKEY_PREVIEW_REPO/robot_eda${PYTHONPATH:+:$PYTHONPATH}"
    exec "$@"
' bash "$workspace" "$@"
