"""Adapters around the existing phase-eight models."""
def task(name, base, work, budget):
    if name in ("point", "region"):
        from aihub_suction_phase9_rgbd import RGBD
        return RGBD(name, base, work, budget)
    if name in ("semantic", "segmentation"):
        from aihub_suction_phase9_yolo import Detection
        return Detection(name, base, work, budget)
    from aihub_suction_phase9_robot import Axis, Behavior
    return (Axis if name == "axis" else Behavior)(base, work, budget)
