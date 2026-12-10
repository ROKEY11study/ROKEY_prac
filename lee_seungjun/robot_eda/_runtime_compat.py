"""Allow historical scripts to use sibling packages when invoked by filepath."""
from pathlib import Path
import sys

project_dir = str(Path(__file__).resolve().parents[1])
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)
