#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_dir=${ROKEY_GAZEBO_RUNTIME:-"$HOME/.local/share/rokey-object-motion"}
if [[ ! -x "$runtime_dir/micromamba" || ! -x "$runtime_dir/gazebo-harmonic/bin/gz" ]]; then
    printf 'Gazebo preview environment is missing at %s\n' "$runtime_dir" >&2
    exit 1
fi

export MAMBA_ROOT_PREFIX="$runtime_dir/mamba"
export PYTHONDONTWRITEBYTECODE=1
exec "$runtime_dir/micromamba" run -p "$runtime_dir/gazebo-harmonic" \
    python "$script_dir/gazebo_preview.py" --software-rendering "$@"
