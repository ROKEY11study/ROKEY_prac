"""Bounded headless Pick-and-Place runner for the simulation namespace."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, Pose, PoseStamped
from moveit_msgs.msg import (
    AllowedCollisionEntry, AttachedCollisionObject, CollisionObject, Constraints,
    JointConstraint, MoveItErrorCodes, PlanningScene, PlanningSceneComponents, RobotState,
)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPlanningScene, GetPositionFK, GetPositionIK, GetStateValidity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import Marker, MarkerArray

from .geometry import stamp_ns, suction_pose

JOINTS=tuple(f"j{i}" for i in range(1,7))
HOME=(0.,-.65,1.30,0.,-.65,0.)
ORIGIN=(.47,-.16,.496)
PLACE=(.48,.22)
HEIGHT=.070
OBJECT="sample_a"
WORLD_Z=.60


class EpisodeError(RuntimeError):
    pass


def pose(p, q=(0.,0.,0.,1.)):
    m=Pose()
    m.position.x,m.position.y,m.position.z=map(float,p)
    m.orientation.x,m.orientation.y,m.orientation.z,m.orientation.w=map(float,q)
    return m


def xyz(position):
    return np.array((position.x,position.y,position.z))


def analytic_seed(point, axis):
    """Planar seed for a near-vertical wrist. MoveIt still solves and validates IK."""
    r=math.hypot(*point[:2])
    a=.25
    b=.34
    reach=r-.22*math.hypot(*axis[:2])
    height=.13+.22*axis[2]-point[2]
    c=np.clip((reach*reach+height*height-a*a-b*b)/(2*a*b),-.999,.999)
    q3=math.acos(c)
    q2=math.atan2(height,reach)-math.atan2(b*math.sin(q3),a+b*math.cos(q3))
    return (math.atan2(point[1],point[0]),q2,q3,0.,math.pi/2-q2-q3,0.)


class Cell(Node):
    def __init__(self, journal):
        super().__init__("suction_episode",parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time",rclpy.Parameter.Type.BOOL,True)])
        self.journal=journal
        self.samples={}
        self.tf=Buffer()
        self.listener=TransformListener(self.tf,self)
        self.create_subscription(JointState,"/joint_states",lambda x:self.samples.update(joints=x),qos_profile_sensor_data)
        self.create_subscription(Pose,f"/cell/object/{OBJECT}/pose",lambda x:self.samples.update(object=x),10)
        self.create_subscription(String,"/cell/suction/state",lambda x:self.samples.update(suction=x.data),10)
        self.create_subscription(String,"/cell/perception",lambda x:self.samples.update(perception=json.loads(x.data)),10)
        self.action=ActionClient(self,FollowJointTrajectory,"/arm_controller/follow_joint_trajectory")
        self.fk=self.create_client(GetPositionFK,"/compute_fk")
        self.ik=self.create_client(GetPositionIK,"/compute_ik")
        self.valid=self.create_client(GetStateValidity,"/check_state_validity")
        self.planner=self.create_client(GetMotionPlan,"/plan_kinematic_path")
        self.scene=self.create_client(ApplyPlanningScene,"/apply_planning_scene")
        self.scene_state=self.create_client(GetPlanningScene,"/get_planning_scene")
        self.reset_obj=self.create_client(SetEntityPose,"/world/suction_cell/set_pose")
        self.target=self.create_publisher(String,"/cell/suction/target",10)
        self.suction=self.create_publisher(Bool,"/cell/suction/request",10)
        self.events=self.create_publisher(String,"/cell/episode_events",30)
        self.issued=self.create_publisher(JointTrajectory,"/cell/issued_trajectory",10)
        self.markers=self.create_publisher(MarkerArray,"/cell/planning_markers",10)
        self.path_markers=self.create_publisher(MarkerArray,"/cell/tcp_path_markers",10)
        self.logs=[]
        self.index=0
        self.condition=""
        self.phase=""
        self.last_goal=None
        self.candidate_count=0

    def event(self, phase, **fields):
        self.phase=phase
        s=self.samples.get("joints")
        measured=dict(zip(s.name,s.position)) if s else {}
        row=dict(episode=self.index,condition=self.condition,stage=phase,sim_ns=self.get_clock().now().nanoseconds,
                 wall_ns=time.time_ns(),measured_joints_rad=measured,**fields)
        text=json.dumps(row,allow_nan=False)
        self.logs.append(row)
        with self.journal.open("a") as f:
            f.write(text+"\n")
        self.events.publish(String(data=text))
        self.get_logger().info(f"{self.index} {self.condition} {phase} {fields.get('reason','')}")
        return row

    def until(self, predicate, timeout, reason):
        stop=time.monotonic()+timeout
        while time.monotonic()<stop:
            if predicate():
                return
            rclpy.spin_once(self,timeout_sec=.04)
        if not predicate():
            raise EpisodeError(reason)

    def await_future(self,future,timeout,reason):
        self.until(future.done,timeout,reason)
        result=future.result()
        if result is None:
            raise EpisodeError(reason)
        return result

    def request(self,client,msg,timeout=5.):
        if not client.wait_for_service(timeout_sec=2.5):
            raise EpisodeError(f"service_missing:{client.srv_name}")
        return self.await_future(client.call_async(msg),timeout,f"service_timeout:{client.srv_name}")

    def ready(self):
        self.until(lambda: "joints" in self.samples and "object" in self.samples and
                   "suction" in self.samples,25.,"missing_joint_pose_or_suction_state")
        if not self.action.wait_for_server(timeout_sec=10.):
            raise EpisodeError("controller_action_unavailable")
        self.until(lambda:self.tf.can_transform("base_link","suction_tip",Time()),5.,
                   "tcp_tf_unavailable")
        self.install_static_scene()

    def state(self, values=None):
        s=RobotState()
        s.joint_state.name=list(JOINTS)
        q=dict(zip(self.samples["joints"].name,self.samples["joints"].position))
        s.joint_state.position=[float(q[x]) for x in JOINTS] if values is None else list(map(float,values))
        s.is_diff=True
        return s

    def box(self, name, dimensions, position, *, frame="base_link", operation=CollisionObject.ADD):
        x=CollisionObject(id=name,operation=operation)
        x.header.frame_id=frame
        if operation==CollisionObject.ADD:
            x.primitives=[SolidPrimitive(type=SolidPrimitive.BOX,dimensions=list(dimensions))]
            x.primitive_poses=[pose(position)]
        return x

    def change_scene(self, objects=(), attached=(), acm=None):
        diff=PlanningScene(is_diff=True)
        diff.world.collision_objects=list(objects)
        diff.robot_state.is_diff=True
        diff.robot_state.attached_collision_objects=list(attached)
        if acm is not None:
            diff.allowed_collision_matrix=acm
        if not self.request(self.scene,ApplyPlanningScene.Request(scene=diff)).success:
            raise EpisodeError("planning_scene_rejected")

    def install_static_scene(self):
        static=[self.box("work_table",(.72,.83,.04),(.52,0.,-.16)),
                self.box("source_guard_b",(.08,.08,.073),(.69,-.28,-.104)),
                self.box("source_guard_c",(.046,.035,.04),(.71,.11,-.12))]
        for number,y in enumerate((PLACE[1]-.112,PLACE[1]+.112)):
            static.append(self.box(f"rim{number}",(.23,.012,.034),(PLACE[0],y,-.123)))
        self.change_scene(static)
        arr=MarkerArray()
        for mid,x in enumerate(static):
            marker=Marker(id=mid,ns="collision_scene",type=Marker.CUBE)
            marker.header=x.header
            marker.pose=x.primitive_poses[0]
            marker.scale.x,marker.scale.y,marker.scale.z=x.primitives[0].dimensions
            marker.color.r=.21
            marker.color.g=.55
            marker.color.a=.30
            arr.markers.append(marker)
        self.markers.publish(arr)
        query=GetPlanningScene.Request()
        query.components.components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        self.default_acm=self.request(self.scene_state,query).scene.allowed_collision_matrix

    def matrix(self, allow, payload_table=False):
        old=self.default_acm
        matrix=type(old)()
        names=list(old.entry_names)
        if "suction_tip" not in names:
            names.append("suction_tip")
        for collision_name in ("target_proxy","payload","work_table"):
            if collision_name not in names:
                names.append(collision_name)
        matrix.entry_names=names
        for i,name in enumerate(names):
            row=[False]*len(names)
            if i<len(old.entry_values):
                entry=old.entry_values[i].enabled
                row[:len(entry)]=entry
            if allow and name in ("suction_tip","target_proxy"):
                row[names.index("target_proxy" if name=="suction_tip" else "suction_tip")]=True
            if payload_table and name in ("payload","work_table"):
                row[names.index("payload" if name=="work_table" else "work_table")]=True
            matrix.entry_values.append(AllowedCollisionEntry(enabled=row))
        return matrix

    def set_target_collision(self, point, allow=False):
        bounds=(.088,.072,HEIGHT-.006)
        center=(point[0],point[1],point[2]-HEIGHT/2-.002)
        self.change_scene([self.box("target_proxy",bounds,center)],acm=self.matrix(allow))

    def carrying(self, on):
        query=GetPlanningScene.Request()
        query.components.components=(PlanningSceneComponents.WORLD_OBJECT_NAMES |
            PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        snapshot=self.request(self.scene_state,query).scene
        world={obj.id for obj in snapshot.world.collision_objects}
        attached={obj.object.id for obj in snapshot.robot_state.attached_collision_objects}
        removed=[self.box(name,(),(),operation=CollisionObject.REMOVE)
                 for name in ("target_proxy","payload") if name in world]
        if on:
            carried=self.box("payload",(.070,.080,.092),(.036,0.,0.),frame="suction_tip")
        elif "payload" in attached:
            carried=self.box("payload",(),(),frame="suction_tip",operation=CollisionObject.REMOVE)
        else:
            carried=None
        items=() if carried is None else (AttachedCollisionObject(
            link_name="suction_tip",object=carried,touch_links=["suction_tip"]),)
        self.change_scene(removed,items,acm=self.matrix(False,payload_table=on))
        if not on and carried is not None:
            # Detaching can reintroduce a payload as a world object.
            world=self.request(self.scene_state,query).scene.world.collision_objects
            if any(item.id=="payload" for item in world):
                self.change_scene([self.box("payload",(),(),operation=CollisionObject.REMOVE)])

    def positions(self):
        state=self.samples.get("joints")
        return dict(zip(state.name,state.position)) if state else {}

    def tcp(self):
        try:
            tf=self.tf.lookup_transform("base_link","suction_tip",Time()).transform
        except TransformException as error:
            raise EpisodeError("tcp_tf_unavailable") from error
        return xyz(tf.translation)

    def fk_check(self):
        request=GetPositionFK.Request()
        request.header.frame_id="base_link"
        request.fk_link_names=["suction_tip"]
        request.robot_state=self.state()
        res=self.request(self.fk,request)
        if res.error_code.val!=MoveItErrorCodes.SUCCESS:
            raise EpisodeError("fk_failed")
        target=xyz(res.pose_stamped[0].pose.position)
        check=float(np.linalg.norm(target-self.tcp()))
        if check>.004:
            raise EpisodeError(f"fk_tf_discrepancy:{check:.5f}m")
        self.event("FK_verified",fk_to_tf_m=check)

    def move_pose(self, position, axis, label):
        if not np.isfinite(position).all() or not (.20<float(position[0])<.77 and
            abs(float(position[1]))<.42 and -.18<float(position[2])<.49):
            raise EpisodeError("pose_outside_workspace")
        q=suction_pose(axis,math.atan2(position[1],position[0]))
        target=PoseStamped(pose=pose(position,q))
        target.header.frame_id="base_link"
        target.header.stamp=self.get_clock().now().to_msg()
        request=GetPositionIK.Request()
        ik=request.ik_request
        ik.group_name="arm"
        ik.ik_link_name="suction_tip"
        ik.avoid_collisions=True
        ik.pose_stamped=target
        ik.robot_state=self.state(analytic_seed(position,axis))
        ik.timeout=DurationMsg(sec=0,nanosec=700_000_000)
        started=time.perf_counter()
        solution=self.request(self.ik,request,timeout=3.)
        if solution.error_code.val!=MoveItErrorCodes.SUCCESS:
            raise EpisodeError(f"ik_failed:{label}:{solution.error_code.val}")
        found=dict(zip(solution.solution.joint_state.name,solution.solution.joint_state.position))
        self.event("IK_verified",goal_phase=label,ik_ms=(time.perf_counter()-started)*1000,
                   target_xyz=position.tolist(),target_quaternion=q.tolist())
        self.move(tuple(found[j] for j in JOINTS),label)
        self.until(lambda: np.linalg.norm(self.tcp()-position)<=.018,1.5,
                   "tcp_target_not_reached:"+label)

    def move(self, values, label):
        if not all(np.isfinite(values)) or max(map(abs,values))>3.14:
            raise EpisodeError("joint_limits_exceeded")
        current=self.request(self.valid,GetStateValidity.Request(robot_state=self.state(),group_name="arm"))
        if not current.valid:
            pairs=",".join(f"{c.contact_body_1}/{c.contact_body_2}" for c in current.contacts)
            raise EpisodeError(f"start_collision_or_constraint:{label}:{pairs}")
        check=self.request(self.valid,GetStateValidity.Request(robot_state=self.state(values),group_name="arm"))
        if not check.valid:
            raise EpisodeError(f"goal_collision_or_constraint:{label}")
        req=GetMotionPlan.Request()
        m=req.motion_plan_request
        m.group_name="arm"
        m.pipeline_id="ompl"
        m.planner_id="RRTConnectkConfigDefault"
        m.start_state=self.state()
        m.num_planning_attempts=1
        m.allowed_planning_time=2.0
        m.max_velocity_scaling_factor=.45
        m.max_acceleration_scaling_factor=.40
        m.goal_constraints=[Constraints(joint_constraints=[
            JointConstraint(joint_name=k,position=float(x),tolerance_above=.002,tolerance_below=.002,weight=1.)
            for k,x in zip(JOINTS,values)])]
        begin=time.perf_counter()
        res=self.request(self.planner,req,timeout=5.).motion_plan_response
        plan_ms=(time.perf_counter()-begin)*1000
        if res.error_code.val!=MoveItErrorCodes.SUCCESS or not res.trajectory.joint_trajectory.points:
            raise EpisodeError(f"planning_failed:{label}:{res.error_code.val}")
        trajectory=res.trajectory.joint_trajectory
        self.publish_tcp_path(trajectory)
        duration=trajectory.points[-1].time_from_start
        goal=FollowJointTrajectory.Goal(trajectory=trajectory)
        self.last_goal=self.await_future(self.action.send_goal_async(goal),4.,"trajectory_accept_timeout")
        if not self.last_goal.accepted:
            raise EpisodeError("trajectory_rejected:"+label)
        self.issued.publish(trajectory)
        source=self.positions()
        self.event(label,command="FollowJointTrajectory",planning_ms=plan_ms,
                   controller_accepted=True,points=len(trajectory.points),start_joint_rad=source,
                   target_joint_rad=dict(zip(trajectory.joint_names,trajectory.points[-1].positions)),
                   target_joint_vel_rad_s=dict(zip(trajectory.joint_names,trajectory.points[-1].velocities)))
        limit=min(45.,15.+4.*(duration.sec+duration.nanosec/1e9))
        done=self.await_future(self.last_goal.get_result_async(),limit,"controller_timeout:"+label)
        self.last_goal=None
        if done.status!=GoalStatus.STATUS_SUCCEEDED or done.result.error_code:
            raise EpisodeError(f"controller_failed:{label}:{done.status}:{done.result.error_code}")

    def publish_tcp_path(self, trajectory):
        line=Marker(ns="planned_tcp",id=0,type=Marker.LINE_STRIP)
        line.header.frame_id="base_link"
        line.header.stamp=self.get_clock().now().to_msg()
        line.scale.x=.007
        line.color.b=1.
        line.color.a=1.
        for idx in np.unique(np.linspace(0,len(trajectory.points)-1,min(7,len(trajectory.points))).astype(int)):
            values=dict(zip(trajectory.joint_names,trajectory.points[idx].positions))
            request=GetPositionFK.Request()
            request.header.frame_id="base_link"
            request.fk_link_names=["suction_tip"]
            request.robot_state=self.state([values[j] for j in JOINTS])
            solution=self.request(self.fk,request)
            if solution.error_code.val==MoveItErrorCodes.SUCCESS:
                line.points.append(solution.pose_stamped[0].pose.position)
        markers=[line]
        for idx,position in enumerate([self.tcp(),xyz(line.points[-1])] if line.points else [self.tcp()]):
            m=Marker(ns="tcp",id=idx,type=Marker.SPHERE)
            m.header=line.header
            m.pose=pose(position)
            m.scale.x=m.scale.y=m.scale.z=.024
            m.color.r=float(idx)
            m.color.g=float(1-idx)
            m.color.a=1.
            markers.append(m)
        self.path_markers.publish(MarkerArray(markers=markers))

    def suction_state(self, on):
        self.suction.publish(Bool(data=on))
        self.event("Suction_on" if on else "Suction_off",command="suction",enabled=on,object=OBJECT)

    def reset(self):
        self.suction_state(False)
        self.until(lambda: not self.samples.get("suction","").startswith("attached:"),2.,"reset_detach_timeout")
        self.carrying(False)
        self.move(HOME,"Home")
        req=SetEntityPose.Request()
        req.entity.name=OBJECT
        req.entity.type=req.entity.MODEL
        req.pose=pose(ORIGIN)
        if not self.request(self.reset_obj,req).success:
            raise EpisodeError("scene_reset_rejected")
        self.target.publish(String(data=OBJECT))
        self.suction.publish(Bool(data=True))
        stop=self.get_clock().now().nanoseconds+250_000_000
        self.until(lambda: self.get_clock().now().nanoseconds>=stop,3.,"clock_did_not_advance")
        if self.samples.get("suction")!="detached":
            raise EpisodeError("empty_air_suction_gate_failed")
        self.suction.publish(Bool(data=False))
        self.event("Empty_air_gate_verified")
        start_ns=self.get_clock().now().nanoseconds
        self.until(lambda: self.get_clock().now().nanoseconds-start_ns>=220_000_000,4.,"clock_did_not_advance")

    def observe(self, condition):
        self.event("Observe")
        if condition=="oracle":
            base=xyz(self.samples["object"].position)-[0,0,WORLD_Z]
            point=base+[0,0,HEIGHT/2]
            return [dict(xyz=point.tolist(),axis=[0.,0.,-1.],source="oracle")]
        def fresh():
            data=self.samples.get("perception",{})
            stamp=data.get("stamp_ns",-100_000_000_000)
            return data.get("valid") and 0<=self.get_clock().now().nanoseconds-stamp<650_000_000
        self.until(fresh,8.,"synchronized_observation_missing")
        if condition=="ml":
            self.until(lambda: fresh() and self.samples["perception"].get("inference") is not None,
                       15.,"frozen_inference_result_missing")
        latest=self.samples["perception"]
        inferred=latest.get("inference") or {}
        if condition=="ml" and inferred.get("error"):
            raise EpisodeError("frozen_worker_error:"+inferred["error"])
        product=inferred.get("product_observation",{})
        self.event("Perception",inference_latency_ms=latest["latency_ms"],observation_stamp=latest["stamp_ns"],
                   product_detections=len(product.get("product_categories",[])))
        candidates=latest["ml" if condition=="ml" else "geometry"]
        if not candidates:
            why=("product_detection_missing" if not product.get("product_categories") else "no_valid_ml_candidate") if condition=="ml" else "no_geometric_candidate"
            raise EpisodeError(why)
        return candidates[:5]

    def episode(self, number, condition):
        self.index,self.condition=number,condition
        self.logs=[]
        self.candidate_count=0
        start=time.monotonic()
        status="failed"
        failure=""
        placed=False
        attach=False
        lifted=False
        try:
            self.reset()
            self.fk_check()
            self.event("Select_target",selection_protocol=condition)
            candidates=self.observe(condition)
            last=""
            for index,c in enumerate(candidates):
                self.candidate_count=index+1
                p=np.asarray(c["xyz"])
                direction=np.asarray(c["axis"])
                if not (np.isfinite(p).all() and direction[2]<-.80):
                    last="candidate_workspace_or_direction_invalid"
                    continue
                self.event("Select_grasp_candidate",candidate=index+1,candidate_xyz=p.tolist(),source=c["source"])
                try:
                    self.set_target_collision(p)
                    self.move_pose(p-direction*.105,direction,"Approach")
                    self.set_target_collision(p,allow=True)
                    self.move_pose(p-direction*.004,direction,"Descend_pick")
                    self.suction_state(True)
                    self.move_pose(p+direction*.004,direction,"Seat_cup")
                    self.event("Contact_verification")
                    self.until(lambda:self.samples.get("suction")=="attached:"+OBJECT,2.5,
                               "contact_or_attachment_unverified")
                    attach=True
                    self.event("Attached",object=OBJECT)
                    break
                except EpisodeError as exc:
                    last=str(exc)
                    self.event("Candidate_rejected",candidate=index+1,reason=last)
                    self.suction_state(False)
                    # Retreat along the verified approach direction before moving to another candidate.
                    if self.last_goal is not None:
                        self.await_future(self.last_goal.cancel_goal_async(),2.,"cancel_timeout")
                        self.last_goal=None
                    if last.startswith(("contact_", "tcp_target_not_reached:Descend")):
                        self.move_pose(p-direction*.105,direction,"Candidate_retreat")
            if not attach:
                raise EpisodeError(last or "all_candidates_invalid")
            self.carrying(True)
            self.move_pose(p-direction*.13,direction,"Lift")
            self.change_scene(acm=self.matrix(False))
            lifted=self.samples["object"].position.z>ORIGIN[2]+.07
            if not lifted or self.samples.get("suction")!="attached:"+OBJECT:
                raise EpisodeError("payload_not_lifted")
            drop=np.array((*PLACE,.46+HEIGHT-WORLD_Z))
            self.move_pose(np.array((.53,.03,.10)),np.array((0.,0.,-1.)),"Transfer")
            self.move_pose(drop+[0,0,.085],np.array((0.,0.,-1.)),"Pre_place")
            self.move_pose(drop+[0,0,.014],np.array((0.,0.,-1.)),"Descend_place")
            self.suction_state(False)
            self.until(lambda:self.samples.get("suction")=="detached",2.5,"release_failed")
            self.carrying(False)
            self.move_pose(drop+[0,0,.08],np.array((0.,0.,-1.)),"Retreat")
            def placed_correctly():
                p=self.samples["object"].position
                return math.hypot(p.x-PLACE[0],p.y-PLACE[1])<.065 and abs(p.z-(.46+HEIGHT/2))<.018
            self.until(placed_correctly,3.,"placement_position_outside_tolerance")
            placed=True
            self.event("Verify_placement",object_world_xyz=xyz(self.samples["object"].position).tolist())
            self.move(HOME,"Final_home")
            status="success"
        except EpisodeError as exc:
            failure=str(exc)
            if self.last_goal is not None:
                self.last_goal.cancel_goal_async()
                self.last_goal=None
            self.suction_state(False)
            self.event("Failed",reason=failure)
        metrics=dict(episode=number,condition=condition,status=status,failure=failure,candidate_attempts=self.candidate_count,
                     attached=attach,lifted=lifted,placed=placed,wall_seconds=time.monotonic()-start,
                     ik_solutions=sum(x["stage"]=="IK_verified" for x in self.logs),
                     issued_trajectories=sum("planning_ms" in x for x in self.logs),
                     detected=any(x.get("product_detections",0)>0 for x in self.logs),
                     collision_or_constraint=any("collision" in x.get("reason","") for x in self.logs),
                     object_end_world_xyz=xyz(self.samples["object"].position).tolist())
        timings=[row["planning_ms"] for row in self.logs if "planning_ms" in row]
        if timings:
            metrics["planning_p50_ms"]=statistics.median(timings)
            metrics["planning_p95_ms"]=float(np.percentile(timings,95))
        self.event("Outcome",outcome=metrics)
        return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition",choices=["oracle","geometry","ml"])
    p.add_argument("output",type=Path)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--offset",type=int,default=0)
    args=p.parse_args()
    if not 1<=args.episodes<=30 or not 0<=args.offset<=29 or args.offset+args.episodes>30:
        p.error("The condition limit is 30 episodes")
    args.output.mkdir(parents=True,exist_ok=True)
    rclpy.init()
    node=Cell(args.output/f"{args.condition}_events.jsonl")
    try:
        node.ready()
        rows=[node.episode(args.offset+i+1,args.condition) for i in range(args.episodes)]
        keys=sorted(set().union(*(r.keys() for r in rows)))
        with (args.output/f"{args.condition}_{args.offset}_results.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(rows,indent=2))
    finally:
        node.destroy_node()
        rclpy.shutdown()
