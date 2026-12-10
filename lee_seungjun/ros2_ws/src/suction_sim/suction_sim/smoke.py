"""Capture direct runtime evidence for the simulation sensor and control graph."""
import argparse
import json
from pathlib import Path
import struct
import time
import zlib

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from rosgraph_msgs.msg import Clock
from controller_manager_msgs.srv import ListControllers
from tf2_ros import Buffer, TransformListener

from .geometry import Camera, depth_meters, image_array, stamp_ns


def png(path, pixels):
    def chunk(name,data):
        return struct.pack(">I",len(data))+name+data+struct.pack(">I",zlib.crc32(name+data))
    h,w=pixels.shape[:2]
    blocks=b"".join(b"\x00"+row.tobytes() for row in pixels)
    header=struct.pack(">IIBBBBB",w,h,8,2,0,0,0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",header)+chunk(b"IDAT",zlib.compress(blocks))+chunk(b"IEND",b""))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--timeout",type=float,default=30.)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rclpy.init()
    node=Node("suction_smoke")
    collected={}
    log={}
    for name,type_ in (("/product_camera/image_raw",Image),("/product_camera/depth/image_raw",Image),
                       ("/product_camera/camera_info",CameraInfo),("/robot_camera/image_raw",Image),
                       ("/joint_states",JointState),("/clock",Clock)):
        node.create_subscription(type_,name,lambda x,topic=name:collected.update({topic:x}),qos_profile_sensor_data)
    tf=Buffer()
    listener=TransformListener(tf,node)
    stop=time.monotonic()+args.timeout
    try:
        frames = ("base_link", "suction_tip", "product_camera_optical_frame", "robot_camera_optical_frame")
        while time.monotonic() < stop:
            if len(collected) == 6 and all(tf.can_transform("world", key, Time()) for key in frames):
                break
            rclpy.spin_once(node,timeout_sec=.2)
        log["topics"]=sorted(collected)
        log["missing_topics"]=sorted(set(("/product_camera/image_raw","/product_camera/depth/image_raw",
          "/product_camera/camera_info","/robot_camera/image_raw","/joint_states","/clock"))-set(collected))
        log["tf"]={k:tf.can_transform("world",k,Time()) for k in frames}
        c=node.create_client(ListControllers,"/controller_manager/list_controllers")
        if c.wait_for_service(timeout_sec=2.):
            future=c.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(node,future,timeout_sec=4.)
            if future.done() and future.result():
                log["controllers"]={x.name:x.state for x in future.result().controller}
        if "/clock" in collected:
            before=stamp_ns(collected["/clock"].clock)
            wall=time.monotonic()
            while time.monotonic()-wall<2.:
                rclpy.spin_once(node,timeout_sec=.05)
            log["real_time_factor"]=(stamp_ns(collected["/clock"].clock)-before)/1e9/(time.monotonic()-wall)
        for key,label in (("/product_camera/image_raw","product"),("/robot_camera/image_raw","robot")):
            if key in collected:
                msg=collected[key]
                png(args.output/f"{label}_rgb.png",image_array(msg))
                log[label]=dict(width=msg.width,height=msg.height,frame=msg.header.frame_id,encoding=msg.encoding)
        d=collected.get("/product_camera/depth/image_raw")
        if d is not None:
            depth=depth_meters(d)
            finite=depth[np.isfinite(depth)&(depth>0)]
            log["depth"]=dict(frame=d.header.frame_id,encoding=d.encoding,valid_count=len(finite),
                              median_m=float(np.median(finite)) if len(finite) else None)
            if "/product_camera/image_raw" in collected:
                log["latest_rgb_depth_skew_ms"]=abs(stamp_ns(d.header.stamp)-stamp_ns(
                    collected["/product_camera/image_raw"].header.stamp))/1e6
        if "/product_camera/camera_info" in collected:
            log["intrinsics"]=Camera.from_info(collected["/product_camera/camera_info"]).intrinsic()
    finally:
        (args.output/"smoke.json").write_text(json.dumps(log,indent=2))
        print(json.dumps(log,indent=2))
        node.destroy_node()
        rclpy.shutdown()
    if log["missing_topics"] or not all(log["tf"].values()) or log.get("controllers",{}).get("arm_controller")!="active":
        raise SystemExit(1)
