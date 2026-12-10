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

    def box(self, name, dimensions, position, *, frame="base_link", quaternion=(0., 0., 0., 1.),
            operation=CollisionObject.ADD):
        x=CollisionObject(id=name,operation=operation)
        x.header.frame_id=frame
        if operation==CollisionObject.ADD:
            x.primitives=[SolidPrimitive(type=SolidPrimitive.BOX,dimensions=list(dimensions))]
            x.primitive_poses=[pose(position, quaternion)]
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

    def install_static_scene(self, dynamic=False):
        query = GetPlanningScene.Request()
        query.components.components = (PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
                                       | PlanningSceneComponents.WORLD_OBJECT_NAMES)
        previous = self.cell.request(self.scene_state, query).scene
        self.default_acm = previous.allowed_collision_matrix
        obsolete = {"source_guard_b", "source_guard_c"} if dynamic else set()
        removed = [self.box(obj.id, (), (), operation=CollisionObject.REMOVE)
                   for obj in previous.world.collision_objects
                   if obj.id in obsolete or obj.id.startswith("rgbd_object_")]
        static = [self.box("work_table", (.72, .83, .04), (.52, 0., -.16))]
        if not dynamic:
            static.extend((self.box("source_guard_b", (.08, .08, .073), (.69, -.28, -.104)),
                           self.box("source_guard_c", (.046, .035, .04), (.71, .11, -.12))))
        for number,y in enumerate((PLACE[1]-.112,PLACE[1]+.112)):
            static.append(self.box(f"rim{number}",(.23,.012,.034),(PLACE[0],y,-.123)))
        self.change_scene([*removed, *static], acm=self.matrix(False))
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
            if name in ("suction_tip", "target_proxy"):
                row[names.index("target_proxy" if name == "suction_tip" else "suction_tip")] = allow
            if name in ("payload", "work_table"):
                row[names.index("payload" if name == "work_table" else "work_table")] = payload_table
            matrix.entry_values.append(AllowedCollisionEntry(enabled=row))
        return matrix

    def set_target_collision(self, point, allow=False):
        bounds=(.088,.072,HEIGHT-.006)
        center=(point[0],point[1],point[2]-HEIGHT/2-.002)
        self.change_scene([self.box("target_proxy",bounds,center)],acm=self.matrix(allow))

    def replace_obstacles(self, objects, selected=None):
        """Replace the previous RGB-D collision proxies with current observations."""
        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        existing = self.cell.request(self.scene_state, query).scene.world.collision_objects
        updates = [self.box(obj.id, (), (), operation=CollisionObject.REMOVE)
                   for obj in existing if obj.id.startswith("rgbd_object_")]
        for obj in objects:
            if obj["id"] != selected:
                updates.append(self.observed_box(f'rgbd_object_{obj["id"]}', obj))
        if updates:
            self.change_scene(updates)

    def observed_box(self, name, obj):
        x1, y1, x2, y2 = obj["bounds_xyxy"]
        height = obj["height_m"]
        return self.box(name, (x2 - x1 + .008, y2 - y1 + .008, height),
                        ((x1 + x2) / 2, (y1 + y2) / 2, obj["center"][2]))

    def dynamic_target(self, obj, *, allow=False):
        self.change_scene([self.observed_box("target_proxy", obj)], acm=self.matrix(allow))

    def carrying(self, on, payload=None):
        query=GetPlanningScene.Request()
        query.components.components=(PlanningSceneComponents.WORLD_OBJECT_NAMES |
            PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        snapshot=self.cell.request(self.scene_state,query).scene
        world={obj.id for obj in snapshot.world.collision_objects}
        attached={obj.object.id for obj in snapshot.robot_state.attached_collision_objects}
        removed=[self.box(name,(),(),operation=CollisionObject.REMOVE)
                 for name in ("target_proxy","payload") if name in world]
        if on:
            if payload is None:
                carried=self.box("payload",(.070,.080,.092),(.036,0.,0.),frame="suction_tip")
            else:
                dimensions, center, orientation = payload
                carried = self.box("payload", dimensions, center, frame="suction_tip",
                                   quaternion=orientation)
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
