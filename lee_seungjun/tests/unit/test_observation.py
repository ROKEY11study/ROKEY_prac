from types import SimpleNamespace

import pytest

from suction_sim.cell_contract import JOINTS
from suction_sim.observation import OPTICAL, validate_observation


def message(time_ns, frame=OPTICAL, width=640):
    seconds, nanoseconds = divmod(time_ns, 1_000_000_000)
    return SimpleNamespace(
        width=width, height=480,
        header=SimpleNamespace(frame_id=frame, stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds)),
    )


@pytest.mark.parametrize(("depth_ns", "cal_ns", "joint_ns", "now_ns", "is_valid"), [
    (55_000_000, 120_000_000, 150_000_000, 650_000_000, True),
    (55_000_001, 0, 0, 0, False),
    (0, 120_000_001, 0, 0, False),
    (0, 0, -150_000_001, 0, False),
    (0, 0, 0, 650_000_001, False),
    (0, 0, 0, -1, False),
])
def test_sensor_timestamp_boundaries(depth_ns, cal_ns, joint_ns, now_ns, is_valid):
    time_ns = 2_000_000_000
    joints = message(time_ns + joint_ns)
    joints.name = list(reversed(JOINTS))
    joints.position = list(reversed(range(6)))
    result = validate_observation(message(time_ns), message(time_ns + depth_ns),
                                  message(time_ns + cal_ns), joints, time_ns + now_ns, 0)
    assert result == (dict(zip(JOINTS, range(6))) if is_valid else None)


def test_rejects_stale_duplicate_mismatched_frame_and_incomplete_joint_map():
    time_ns = 2_000_000_000
    rgb, depth, camera = [message(time_ns) for _ in range(3)]
    joints = message(time_ns)
    joints.name, joints.position = list(JOINTS), [0.] * 6
    assert validate_observation(rgb, depth, camera, joints, time_ns, time_ns) is None
    assert validate_observation(rgb, message(time_ns, frame="incorrect"), camera, joints, time_ns, 0) is None
    assert validate_observation(rgb, depth, message(time_ns, width=639), joints, time_ns, 0) is None
    joints.position[4] = float("nan")
    assert validate_observation(rgb, depth, camera, joints, time_ns, 0) is None
    joints.position.pop()
    assert validate_observation(rgb, depth, camera, joints, time_ns, 0) is None
