"""Stamped sensor ingress and simulation-only metric grasp transport."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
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

from .geometry import Camera, depth_meters, image_array, outward_axis, point_and_normal, rotation, stamp_ns, valid_depth

OPTICAL="product_camera_optical_frame"
JOINTS=tuple(f"j{i}" for i in range(1,7))
# The center of the source tray defines the task search window in base_link.
SOURCE=(.47,-.16)
TOP=-.14


def camera_transform(msg):
    value=msg.transform
    p=value.translation
    q=value.rotation
    return rotation((q.x,q.y,q.z,q.w)),np.array((p.x,p.y,p.z))


def source_candidates(depth, cam, rot, shift):
    ys,xs=np.mgrid[0:depth.shape[0]:4,0:depth.shape[1]:4]
    z=depth[ys,xs]
    mask=valid_depth(z)
    pix=np.column_stack((xs[mask],ys[mask]))
    p=cam.pixel_to_point(xs[mask],ys[mask],z[mask]).T@rot.T+shift
    select=(abs(p[:,0]-SOURCE[0])<.085)&(abs(p[:,1]-SOURCE[1])<.075)
    select&=(p[:,2]>TOP+.024)&(p[:,2]<TOP+.16)
    p,pix=p[select],pix[select]
    candidates=[]
    if len(p):
        high=p[:,2]>=np.median(p[:,2])-.007
        center=np.median(p[high,:2],axis=0)
        for i in np.argsort(np.linalg.norm(p[:,:2]-center,axis=1)):
            u,v=map(int,pix[i])
            if any(np.linalg.norm(np.asarray([u,v])-np.asarray(c["uv"]))<12 for c in candidates):
                continue
            try:
                pt,n=point_and_normal(depth,cam,u,v)
            except ValueError:
                continue
            n=rot@n
            if n[2]<.82:
                continue
            candidates.append(dict(uv=[u,v], xyz=(rot@pt+shift).tolist(), axis=(-n).tolist(), source="geometry"))
            if len(candidates)==5:
                break
    return candidates


class Perception(Node):
    def __init__(self):
        super().__init__("suction_perception")
        for key, value in (("manifest",""),("worker",""),("worker_python","/usr/bin/python"),
                           ("worker_pythonpath",""),("enable_ml",False)):
            self.declare_parameter(key,value)
        self.samples={}
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="frozen_inference")
        self.future=None
        self.proc=None
        self.scratch=tempfile.TemporaryDirectory(prefix="suction_sim_")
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
            self.start_worker()

    def start_worker(self):
        param=lambda k:self.get_parameter(k).value
        if not Path(param("worker")).is_file() or not Path(param("manifest")).is_file():
            raise ValueError("The worker script and frozen manifest are required with enable_ml")
        env={**os.environ,"PYTHONPATH":param("worker_pythonpath")}
        # The CUDA worker uses its preexisting import path. ROS never imports PyTorch.
        self.proc=subprocess.Popen([param("worker_python"),"-u",param("worker"),param("manifest")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)

    def run_worker(self, rgb, depth, robot, camera):
        if self.proc.poll() is not None:
            raise RuntimeError("The frozen perception worker exited")
        if not getattr(self,"ready",False):
            ready=self.proc.stdout.readline()
            if not ready or not json.loads(ready).get("ready"):
                raise RuntimeError("The frozen perception worker did not load")
            self.ready=True
        paths={}
        for key,value in (("rgb",rgb),("depth",np.where(valid_depth(depth),np.rint(depth*1000),0).astype(np.uint16)),("robot",robot)):
            if value is not None:
                path=Path(self.scratch.name)/f"{key}.npy"
                np.save(path,value,allow_pickle=False)
                paths[key]=str(path)
        self.proc.stdin.write(json.dumps(dict(paths,intrinsics=camera.intrinsic()))+"\n")
        self.proc.stdin.flush()
        result=self.proc.stdout.readline()
        if not result:
            raise RuntimeError("The frozen worker closed the response stream")
        return json.loads(result)

    def tick(self):
        if self.future and self.future.done():
            self.finish()
        if self.future or not all(x in self.samples for x in ("rgb","depth","cal","joint")):
            return
        img,dep,cal,js=[self.samples[x] for x in ("rgb","depth","cal","joint")]
        frame=stamp_ns(img.header.stamp)
        now=self.get_clock().now().nanoseconds
        if frame==self.previous or frame<=0 or not 0<=now-frame<=650_000_000:
            return
        if abs(stamp_ns(dep.header.stamp)-frame)>55_000_000 or abs(stamp_ns(cal.header.stamp)-frame)>120_000_000:
            return
        if abs(stamp_ns(js.header.stamp)-frame)>150_000_000:
            return
        if img.header.frame_id != OPTICAL or dep.header.frame_id != OPTICAL or cal.header.frame_id != OPTICAL:
            return
        if (img.width,img.height)!=(dep.width,dep.height) or (cal.width,cal.height)!=(img.width,img.height):
            return
        joints=dict(zip(js.name,js.position))
        if not all(k in joints and np.isfinite(joints[k]) for k in JOINTS):
            return
        try:
            trans=self.tf.lookup_transform("base_link",OPTICAL,Time.from_msg(img.header.stamp))
            camera=Camera.from_info(cal)
            rgb=image_array(img)
            depth=depth_meters(dep)
            rot,shift=camera_transform(trans)
            geometry=source_candidates(depth,camera,rot,shift)
            robot_msg=self.samples.get("robot")
            synchronized=robot_msg is not None and abs(stamp_ns(robot_msg.header.stamp)-frame)<=150_000_000
            robot=image_array(robot_msg) if synchronized else None
        except (ValueError,KeyError,TransformException):
            return
        self.previous=frame
        self.snapshot=(img.header,rgb,depth,camera,rot,shift,joints,geometry,time.perf_counter(),int(stamp_ns(dep.header.stamp)-frame))
        self.publish_cloud(img.header,depth,camera)
        if self.proc:
            self.future=self.pool.submit(self.run_worker,rgb,depth,robot,camera)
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
        fresh=0<=self.get_clock().now().nanoseconds-timestamp<=700_000_000
        result=dict(stamp_ns=timestamp,frame_id="base_link",rgb_depth_skew_ns=skew,valid=fresh,
                    geometry=geometric if fresh else [],ml=[],latency_ms=(time.perf_counter()-begin)*1000,
                    measured_joints_rad=joints,inference=inference,success_probability=None)
        if inference and fresh and not inference.get("error"):
            product=inference["product_observation"]
            boxes=product["product_categories"]
            axis=product.get("learned_axis")
            for candidate in product["candidates"][:5]:
                u,v=candidate["uv"]
                try:
                    metric,n=point_and_normal(depth,camera,u,v)
                    x=rot@metric+shift
                    if not (abs(x[0]-SOURCE[0])<.13 and abs(x[1]-SOURCE[1])<.12 and x[2]>TOP+.015):
                        continue
                    if not any(b["bbox"][0]<=u<=b["bbox"][2] and b["bbox"][1]<=v<=b["bbox"][3] for b in boxes):
                        continue
                    if axis is None:
                        continue
                    # The frozen API attaches its axis only to its first point.
                    if candidate is product["candidates"][0]:
                        vector=outward_axis(axis["axis_camera"],n)
                    else:
                        vector=-n
                    if (rot@vector)[2]>-.80:
                        continue
                    result["ml"].append(dict(uv=[u,v],xyz=x.tolist(),axis=(rot@vector).tolist(),
                         source="frozen_axis" if candidate is product["candidates"][0] else "frozen_point_surface_normal"))
                except (ValueError,KeyError):
                    continue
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
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.pool.shutdown(cancel_futures=True)
        self.scratch.cleanup()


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
