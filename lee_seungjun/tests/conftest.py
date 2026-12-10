"""Use the source packages without requiring either runtime to install the project."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "ros2_ws/src/suction_sim")]
