"""Compatibility entry point for ROS configurations from the 10차 research."""
import _runtime_compat  # Add sibling packages for historical script invocations.
from runtime.worker import cli, main


if __name__ == "__main__":
    cli()
