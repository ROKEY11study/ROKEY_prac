"""Read deployment manifests while preserving the paths recorded by each release."""
import json
from pathlib import Path


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text())
