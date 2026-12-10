import os
from pathlib import Path
import sys

import numpy as np
import pytest

from suction_sim.geometry import Camera
from suction_sim.worker import InferenceWorker


def test_worker_serializes_millimeter_depth_and_reuses_one_process(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text('''
import json
import os
import sys
import numpy as np
print(json.dumps({"ready": True}), flush=True)
print("out-of-band log", file=sys.stderr)
for line in sys.stdin:
    request = json.loads(line)
    paths = request
    depth = np.load(paths["depth"], allow_pickle=False)
    print(json.dumps({"depth": depth.tolist(), "dtype": str(depth.dtype),
                      "robot": "robot" in paths, "intrinsics": request["intrinsics"],
                      "pid": os.getpid()}), flush=True)
''')
    worker = InferenceWorker(str(script), str(script), sys.executable, os.environ.get("PYTHONPATH", ""))
    scratch = Path(worker.scratch.name)
    try:
        rgb = np.zeros((1, 5, 3), dtype=np.uint8)
        depth = np.array([[.10, 1.25, 3., 3.1, np.nan]])
        camera = Camera(fx=1., fy=1., cx=0., cy=0.)
        first = worker.predict(rgb, depth, None, camera)
        second = worker.predict(rgb, depth, rgb, camera)
        assert first == {"depth": [[100, 1250, 3000, 0, 0]], "dtype": "uint16", "robot": False,
                         "intrinsics": camera.intrinsic(), "pid": second["pid"]}
        assert second == {**first, "robot": True}
    finally:
        worker.stop()
        worker.cleanup()
    assert not scratch.exists()


@pytest.mark.parametrize(("answer", "exception", "message"), [
    ("", RuntimeError, "closed the response stream"),
    ("not a JSON line", ValueError, "Expecting value"),
])
def test_worker_preserves_eof_and_malformed_json_errors(tmp_path, answer, exception, message):
    script = tmp_path / "worker.py"
    terminal = f"print({answer!r}, flush=True)" if answer else ""
    script.write_text(
        'import sys\nprint(\'{"ready": true}\', flush=True)\nsys.stdin.readline()\n' + terminal
    )
    worker = InferenceWorker(str(script), str(script), sys.executable, "")
    try:
        with pytest.raises(exception, match=message):
            worker.predict(np.zeros((1, 1, 3)), np.ones((1, 1)), None, Camera(1., 1., 0., 0.))
    finally:
        worker.stop()
        worker.cleanup()


def test_worker_requires_manifest_and_script(tmp_path):
    with pytest.raises(ValueError, match="frozen manifest"):
        InferenceWorker(str(tmp_path), str(tmp_path / "missing"), sys.executable, "")
