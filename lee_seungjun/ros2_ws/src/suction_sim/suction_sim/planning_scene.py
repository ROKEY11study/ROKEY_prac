"""MoveIt collision objects and the limited suction contact allowances."""
from moveit_msgs.msg import (
    AllowedCollisionEntry, AttachedCollisionObject, CollisionObject, PlanningScene, PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import SolidPrimitive
from visualization_msgs.msg import Marker, MarkerArray

from .cell_contract import EpisodeError, HEIGHT, PLACE
from .motion import pose


class CollisionScene:
    def __init__(self, cell):
        self.cell = cell
        self.scene = cell.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.scene_state = cell.create_client(GetPlanningScene, "/get_planning_scene")
        self.markers = cell.create_publisher(MarkerArray, "/cell/planning_markers", 10)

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
        if not self.cell.request(self.scene,ApplyPlanningScene.Request(scene=diff)).success:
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
        self.default_acm=self.cell.request(self.scene_state,query).scene.allowed_collision_matrix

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
        snapshot=self.cell.request(self.scene_state,query).scene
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
            world=self.cell.request(self.scene_state,query).scene.world.collision_objects
            if any(item.id=="payload" for item in world):
                self.change_scene([self.box("payload",(),(),operation=CollisionObject.REMOVE)])
