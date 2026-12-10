"""Sensor timestamp, frame, image-size and joint ordering checks."""
import numpy as np

from .cell_contract import CAMERA_INFO_SKEW_NS, INPUT_MAX_AGE_NS, JOINTS, JOINT_SKEW_NS, RGB_DEPTH_SKEW_NS
from .geometry import stamp_ns

OPTICAL = "product_camera_optical_frame"


def validate_observation(img, dep, cal, js, now, previous):
    """Return the joint map for a new, synchronized observation."""
    frame=stamp_ns(img.header.stamp)
    if frame==previous or frame<=0 or not 0<=now-frame<=INPUT_MAX_AGE_NS:
        return None
    if abs(stamp_ns(dep.header.stamp)-frame)>RGB_DEPTH_SKEW_NS or abs(stamp_ns(cal.header.stamp)-frame)>CAMERA_INFO_SKEW_NS:
        return None
    if abs(stamp_ns(js.header.stamp)-frame)>JOINT_SKEW_NS:
        return None
    if img.header.frame_id != OPTICAL or dep.header.frame_id != OPTICAL or cal.header.frame_id != OPTICAL:
        return None
    if (img.width,img.height)!=(dep.width,dep.height) or (cal.width,cal.height)!=(img.width,img.height):
        return None
    joints=dict(zip(js.name,js.position))
    if not all(k in joints and np.isfinite(joints[k]) for k in JOINTS):
        return None
    return joints
