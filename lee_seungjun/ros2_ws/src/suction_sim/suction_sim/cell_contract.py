"""Python constants for the fixed suction simulation cell."""

JOINTS = tuple(f"j{i}" for i in range(1, 7))
HOME = (0., -.65, 1.30, 0., -.65, 0.)
ORIGIN = (.47, -.16, .496)
PLACE = (.48, .22)
HEIGHT = .070
OBJECT = "sample_a"
WORLD_Z = .60

# Task search window and height datum in base_link.
SOURCE = ORIGIN[:2]
TOP = -.14

RGB_DEPTH_SKEW_NS = 55_000_000
CAMERA_INFO_SKEW_NS = 120_000_000
JOINT_SKEW_NS = 150_000_000
ROBOT_RGB_SKEW_NS = 150_000_000
INPUT_MAX_AGE_NS = 650_000_000
RESULT_MAX_AGE_NS = 700_000_000


class EpisodeError(RuntimeError):
    """A bounded simulation step could not complete."""
