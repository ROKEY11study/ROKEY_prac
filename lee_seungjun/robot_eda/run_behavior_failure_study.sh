#!/usr/bin/env bash
set -euo pipefail

eda=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$eda")
output=${1:-"$eda/behavior_failure_results"}
python=${ROKEY_ML_PYTHON:-"$HOME/venvs/ai/bin/python3"}
export PYTHONPATH="${ROKEY_BEHAVIOR_SITE:-"$repo/.venv-behavior-failure/site"}:$repo/.venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
mkdir -p "$output"
output=$(cd -- "$output" && pwd)
if [[ ! -f "$output/.gitignore" ]]; then
    printf '/cache/\n/models/\n*.npz\n*.joblib\n*.pt\n*.sqlite3\n' > "$output/.gitignore"
fi
deadline=$("$python" - "$output" <<'PY'
from datetime import datetime, timedelta
from pathlib import Path
import json
import sys

path = Path(sys.argv[1]) / "study_budget.json"
if not path.exists():
    start = datetime.now().astimezone()
    end = start + timedelta(hours=6)
    path.write_text(json.dumps(dict(started=start.isoformat(), deadline=end.isoformat(), hours=6), indent=2)+"\n")
limit = json.loads(path.read_text())["deadline"]
print(int(datetime.fromisoformat(limit).timestamp()), end="")
PY
)

run() {
    local script=$1
    shift
    local remaining=$((deadline-$(date +%s)))
    if ((remaining <= 0)); then
        printf 'The six-hour study budget ended. Existing checkpoints are retained.\n' >&2
        return 2
    fi
    timeout --signal=TERM --kill-after=15s "${remaining}s" "$python" "$eda/$script" "$output" "$@"
}
if [[ ! -f "$output/baseline_run.json" ]]; then
    run behavior_failure_analysis.py
fi
run behavior_failure_nested.py
run behavior_failure_extensions.py
run behavior_failure_policies.py
if [[ ! -f "$output/knn_numeric_audit.csv" ]]; then
    run behavior_failure_distance_audit.py
fi
run behavior_failure_optimize.py
run behavior_failure_supplements.py
run behavior_failure_supplements.py --seed-check 43
run behavior_failure_benchmark.py
run behavior_failure_report.py
