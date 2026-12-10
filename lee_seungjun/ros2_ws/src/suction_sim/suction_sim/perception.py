"""Stamped sensor ingress and simulation-only metric grasp transport."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import Point
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformException, TransformListener

from .candidates import model_candidates, source_candidates
from .cell_contract import JOINTS as JOINTS
from .cell_contract import RESULT_MAX_AGE_NS, ROBOT_RGB_SKEW_NS
from .geometry import Camera, depth_meters, image_array, rotation, stamp_ns, valid_depth
from .observation import OPTICAL, validate_observation
from .worker import InferenceWorker


def camera_transform(msg):
    value=msg.transform
    p=value.translation
    q=value.rotation
    return rotation((q.x,q.y,q.z,q.w)),np.array((p.x,p.y,p.z))


class Perception(Node):
    def __init__(self):
        super().__init__("suction_perception")
        for key, value in (("manifest",""),("worker",""),("worker_python","/usr/bin/python"),
                           ("worker_pythonpath",""),("enable_ml",False)):
            self.declare_parameter(key,value)
        self.samples={}
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="frozen_inference")
        self.future=None
        self.worker = None
        self.tf=Buffer()
        self.listener=TransformListener(self.tf,self)
        for key, topic, cls in (("rgb","/product_camera/image_raw",Image),("depth","/product_camera/depth/image_raw",Image),
                                ("cal","/product_camera/camera_info",CameraInfo),("robot","/robot_camera/image_raw",Image),
                                ("joint","/joint_states",JointState)):
            self.create_subscription(cls,topic,lambda message, channel=key:self.samples.update({channel:message}),qos_profile_sensor_data)
        self.result=self.create_publisher(String,"/cell/perception",10)
        self.markers=self.create_publisher(MarkerArray,"/cell/candidates_markers",10)
        self.cloud=self.create_publisher(PointCloud2,"/cell/product_cloud",qos_profile_sensor_data)
        self.mask=self.create_publisher(Image,"/cell/product_mask",qos_profile_sensor_data)
        self.region=self.create_publisher(Image,"/cell/suction_mask",qos_profile_sensor_data)
        self.create_timer(.12,self.tick)
        self.previous=-1
        if self.get_parameter("enable_ml").value:
            self.worker = InferenceWorker(
                script=self.get_parameter("worker").value,
                manifest=self.get_parameter("manifest").value,
                python=self.get_parameter("worker_python").value,
                pythonpath=self.get_parameter("worker_pythonpath").value,
            )

    def tick(self):
        if self.future and self.future.done():
            self.finish()
        if self.future or not all(x in self.samples for x in ("rgb","depth","cal","joint")):
            return
        img,dep,cal,js=[self.samples[x] for x in ("rgb","depth","cal","joint")]
        now = self.get_clock().now().nanoseconds
        joints = validate_observation(img, dep, cal, js, now, self.previous)
        if joints is None:
            return
        frame = stamp_ns(img.header.stamp)
        try:
            trans=self.tf.lookup_transform("base_link",OPTICAL,Time.from_msg(img.header.stamp))
            camera=Camera.from_info(cal)
            rgb=image_array(img)
            depth=depth_meters(dep)
            rot,shift=camera_transform(trans)
            geometry=source_candidates(depth,camera,rot,shift)
            robot_msg=self.samples.get("robot")
            synchronized=robot_msg is not None and abs(stamp_ns(robot_msg.header.stamp)-frame)<=ROBOT_RGB_SKEW_NS
            robot=image_array(robot_msg) if synchronized else None
        except (ValueError,KeyError,TransformException):
            return
        self.previous=frame
        self.snapshot=(img.header,rgb,depth,camera,rot,shift,joints,geometry,time.perf_counter(),int(stamp_ns(dep.header.stamp)-frame))
        self.publish_cloud(img.header,depth,camera)
        if self.worker:
            self.future=self.pool.submit(self.worker.predict,rgb,depth,robot,camera)
        else:
            self.emit(None)

    def finish(self):
        task=self.future
        self.future=None
        try:
            inference=task.result()
        except (ValueError,RuntimeError,OSError) as exc:
            inference={"error":str(exc)}
        self.emit(inference)

    def emit(self,inference):
        header,rgb,depth,camera,rot,shift,joints,geometric,begin,skew=self.snapshot
        timestamp=stamp_ns(header.stamp)
        fresh=0<=self.get_clock().now().nanoseconds-timestamp<=RESULT_MAX_AGE_NS
        result=dict(stamp_ns=timestamp,frame_id="base_link",rgb_depth_skew_ns=skew,valid=fresh,
                    geometry=geometric if fresh else [],ml=[],latency_ms=(time.perf_counter()-begin)*1000,
                    measured_joints_rad=joints,inference=inference,success_probability=None)
        if inference and fresh and not inference.get("error"):
            product=inference["product_observation"]
            result["ml"] = model_candidates(product, depth, camera, rot, shift)
            self.publish_masks(header,rgb.shape,product)
        self.result.publish(String(data=json.dumps(result,allow_nan=False)))
        self.publish_markers(result,header)

    def publish_cloud(self,header,depth,cam):
        yy,xx=np.mgrid[0:depth.shape[0]:8,0:depth.shape[1]:8]
        z=depth[yy,xx]
        mask=valid_depth(z)
        p=cam.pixel_to_point(xx[mask],yy[mask],z[mask]).T.astype("<f4")
        msg=PointCloud2(header=header,height=1,width=len(p),is_dense=True,is_bigendian=False,point_step=12,
                        row_step=12*len(p),data=p.tobytes())
        msg.fields=[PointField(name=k,offset=4*i,datatype=PointField.FLOAT32,count=1) for i,k in enumerate(("x","y","z"))]
        self.cloud.publish(msg)

    def publish_masks(self,header,shape,product):
        h,w=shape[:2]
        # Scan-line filling keeps the ROS wrapper independent of the CUDA environment.
        image=np.zeros((h,w),dtype=np.uint8)
        for polygon in product.get("instance_polygons",[]):
            if len(polygon)<3:
                continue
            pts=np.asarray(polygon,dtype=float)
            for y in range(max(0,int(pts[:,1].min())),min(h,int(pts[:,1].max())+1)):
                shifted=np.roll(pts,-1,axis=0)
                edges=(pts[:,1]>y)!=(shifted[:,1]>y)
                a,b=pts[edges],shifted[edges]
                x=np.sort(a[:,0]+(y-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1])).astype(int)
                for lo,hi in zip(x[::2],x[1::2]):
                    image[y,max(0,lo):min(w,hi+1)]=255
        self.mask.publish(Image(header=header,height=h,width=w,encoding="mono8",step=w,data=image.tobytes()))
        region=product["suction_region"]
        rh,rw=region["shape"]
        dense=np.zeros(rh*rw,dtype=np.uint8)
        for start,length in region["positive_runs"]:
            dense[start:start+length]=255
        self.region.publish(Image(header=header,height=rh,width=rw,encoding="mono8",step=rw,data=dense.tobytes()))

    def publish_markers(self,result,header):
        arr=MarkerArray()
        arr.markers.append(Marker(action=Marker.DELETEALL))
        for label,color in (("geometry",.25),("ml",.9)):
            for i,c in enumerate(result[label]):
                m=Marker()
                m.header.stamp=header.stamp
                m.header.frame_id="base_link"
                m.ns=label
                m.id=i
                m.type=Marker.ARROW
                start=np.asarray(c["xyz"])
                end=start-np.asarray(c["axis"])*.06
                m.points=[Point(x=float(p[0]),y=float(p[1]),z=float(p[2])) for p in (end,start)]
                m.scale.x=.008
                m.scale.y=.018
                m.color.r=color
                m.color.g=.9-color/2
                m.color.a=1.
                arr.markers.append(m)
        self.markers.publish(arr)

    def close(self):
        if self.worker:
            self.worker.stop()
        self.pool.shutdown(cancel_futures=True)
        if self.worker:
            self.worker.cleanup()


def main():
    rclpy.init()
    node=Perception()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
