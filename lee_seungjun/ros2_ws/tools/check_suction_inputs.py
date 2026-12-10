#!/usr/bin/env python3
"""Exercise the actual ROS node's input gates in a separate DDS domain."""
from pathlib import Path
import argparse
import json
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Header, String
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster

from suction_sim.perception import JOINTS, OPTICAL, Perception


def main(output):
    rclpy.init()
    perception=Perception()
    sender=Node("sensor_contract_probe")
    exe=SingleThreadedExecutor()
    exe.add_node(sender)
    exe.add_node(perception)
    received=[]
    sender.create_subscription(String,"/cell/perception",lambda m:received.append(json.loads(m.data)),10)
    broadcaster=StaticTransformBroadcaster(sender)
    transform=TransformStamped()
    transform.header.frame_id="base_link"
    transform.child_frame_id=OPTICAL
    transform.transform.rotation.w=1.
    broadcaster.sendTransform(transform)
    rgb=sender.create_publisher(Image,"/product_camera/image_raw",qos_profile_sensor_data)
    depth=sender.create_publisher(Image,"/product_camera/depth/image_raw",qos_profile_sensor_data)
    cal=sender.create_publisher(CameraInfo,"/product_camera/camera_info",qos_profile_sensor_data)
    joints=sender.create_publisher(JointState,"/joint_states",qos_profile_sensor_data)
    def spin(seconds):
        stop=time.monotonic()+seconds
        while time.monotonic()<stop:
            exe.spin_once(timeout_sec=.03)
    cases={}
    try:
        spin(.8)
        for case in ("missing_joint","stale","rgb_depth_skew","joint_skew","frame_mismatch","unregistered_size","valid"):
            seen=len(received)
            now=sender.get_clock().now()
            stamp=now-Duration(seconds=2.) if case=="stale" else now
            raw=Header(stamp=stamp.to_msg(),frame_id=OPTICAL)
            dz=stamp+Duration(seconds=.16) if case=="rgb_depth_skew" else stamp
            dh=Header(stamp=dz.to_msg(),frame_id="incorrect_optical" if case=="frame_mismatch" else OPTICAL)
            jt=stamp-Duration(seconds=.45) if case=="joint_skew" else stamp
            width=59 if case=="unregistered_size" else 64
            rgb.publish(Image(header=raw,width=64,height=48,encoding="rgb8",step=192,data=bytes(64*48*3)))
            depth.publish(Image(header=dh,width=width,height=48,encoding="32FC1",step=width*4,
                                data=np.full((48,width),.8,dtype="<f4").tobytes()))
            info=CameraInfo(header=raw,height=48,width=64,k=[60.,0.,32.,0.,60.,24.,0.,0.,1.])
            cal.publish(info)
            if case!="missing_joint":
                joints.publish(JointState(header=Header(stamp=jt.to_msg()),name=list(JOINTS),position=[0.]*6))
            spin(.35)
            result=received[seen:]
            cases[case]=dict(outputs=len(result),passed=(len(result)>0 and result[0]["valid"]) if case=="valid" else not result)
    finally:
        output.write_text(json.dumps(cases,indent=2)+"\n")
        print(json.dumps(cases,indent=2))
        perception.close()
        perception.destroy_node()
        sender.destroy_node()
        exe.shutdown()
        rclpy.shutdown()
    if not all(x["passed"] for x in cases.values()):
        raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
