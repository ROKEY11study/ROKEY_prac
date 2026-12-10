#!/usr/bin/env bash
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/suction_env.sh"
suction_source_install
exec ros2 run suction_sim episode "$@"
