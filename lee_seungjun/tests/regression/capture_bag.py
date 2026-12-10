"""Capture synchronized model inputs from an existing local Gazebo recording."""
import sys
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import CameraInfo, Image
from suction_sim.geometry import Camera, depth_meters, image_array, stamp_ns, valid_depth

bag, out = map(Path, sys.argv[1:])
topics = {
    "/product_camera/camera_info": ("camera", CameraInfo),
    "/product_camera/image_raw": ("rgb", Image),
    "/product_camera/depth/image_raw": ("depth", Image),
    "/robot_camera/image_raw": ("robot", Image),
}
reader = SequentialReader()
reader.open(StorageOptions(uri=str(bag), storage_id="mcap"), ConverterOptions("cdr", "cdr"))
frames = {}
while reader.has_next():
    topic, packet, _ = reader.read_next()
    if topic in topics:
        name, cls = topics[topic]
        frames[name] = deserialize_message(packet, cls)
    if len(frames) == 4 and abs(stamp_ns(frames["depth"].header.stamp) - stamp_ns(frames["rgb"].header.stamp)) <= 55_000_000:
        depth = depth_meters(frames["depth"])
        depth = np.where(valid_depth(depth), np.rint(depth * 1000), 0).astype(np.uint16)
        camera = Camera.from_info(frames["camera"])
        with out.open("xb") as stream:
            np.savez(stream, rgb=image_array(frames["rgb"]), depth=depth, robot=image_array(frames["robot"]),
                     intrinsics=list(camera.intrinsic().values()), stamp=stamp_ns(frames["rgb"].header.stamp))
        break
else:
    raise RuntimeError("No synchronized RGB-D capture in bag")
