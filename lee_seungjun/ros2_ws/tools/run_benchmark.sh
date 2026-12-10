#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/suction_env.sh"
suction_source_install
exec python3 "$suction_tools_dir/benchmark_dynamic_cell.py" "$@"
