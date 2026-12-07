"""Run existing inference in the environment that created the frozen estimators."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from object_motion import MODES, OBJECTS, STAGES, PostureModels, raw_values


def generate(models, request):
    object_name, mode = request["object_name"], request["mode"]
    behavior = request["behavior"]
    count, seed = request["count"], request["seed"]
    if object_name not in OBJECTS or mode not in MODES or not 1 <= count <= 512 or not 0 <= seed < 2**63:
        raise ValueError("Unsupported object, mode, candidate count or seed.")
    # An explicit behavior may also be a supported failure observation.
    behaviors = (behavior,) if behavior else STAGES
    initial = request["initial"]
    if initial and (len(initial) != 6 or not np.isfinite(initial).all()):
        raise ValueError("Initial posture must contain six finite raw coordinates.")
    rows, candidates = models.chain(
        object_name, mode, count, seed, behaviors=behaviors, current_raw=initial or None
    )
    selected = [row for row in rows if row["status"] == "selected"]
    skipped = [row["behavior"] for row in rows if row["status"] != "selected"]
    if not selected or (not behavior and len(selected) < 2):
        raise ValueError(f"No usable saved posture condition for {object_name}/{behavior or 'sequence'}/{mode}.")
    reference = initial or np.median(
        raw_values(models.train[object_name, selected[0]["behavior"]]), axis=0
    ).tolist()
    return {
        "selected": [row["raw_position"] for row in selected],
        "reference": reference,
        "candidates": candidates,
        "skipped": skipped,
    }


def main():
    started = perf_counter()
    eda = Path(sys.argv[1])
    with threadpool_limits(limits=2):
        models = PostureModels(eda)
        checksum = hashlib.sha256()
        for path in [*models.files, eda / "training_results/frames.csv"]:
            checksum.update(hashlib.sha256(path.read_bytes()).digest())
        print(json.dumps({"version": checksum.hexdigest(), "load_ms": (perf_counter()-started)*1000}), flush=True)
        for line in sys.stdin:
            started = perf_counter()
            try:
                output = generate(models, json.loads(line))
                output.update(ok=True, generation_ms=(perf_counter()-started)*1000)
            except (ValueError, KeyError, FloatingPointError) as error:
                output = {"ok": False, "message": str(error)}
            print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
