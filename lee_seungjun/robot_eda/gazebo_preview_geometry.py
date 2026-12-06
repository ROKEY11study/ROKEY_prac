"""Visualization-only geometry and conservative checks for the assumed chain."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


WORLD = "aihub_preview"
NAMES = tuple(f"preview_link_{n}" for n in range(1, 7))
COLORS = ("0.10 0.28 0.40 1", "0.12 0.45 0.62 1", "0.10 0.59 0.65 1",
          "0.33 0.66 0.63 1", "0.85 0.44 0.16 1", "0.97 0.64 0.20 1")


class PreviewArm:
    def __init__(self, config):
        if config["source_unit_assumption"] not in ("deg", "rad"):
            raise ValueError("The display mapping must specify its assumed source unit.")
        self.order = tuple(config["joint_order"])
        if set(self.order) != {f"j{i}" for i in range(1, 7)} or len(self.order) != 6:
            raise ValueError("Specify each of the six input joints exactly once.")
        self.axes = np.asarray(config["axis_vectors"], dtype=float)
        self.offsets = np.asarray(config["link_offsets_m"], dtype=float)
        self.base = np.asarray(config["base_xyz_m"], dtype=float)
        self.zero = np.asarray(config["display_zero_radians"], dtype=float)
        self.directions = np.asarray(config["directions"], dtype=float)
        self.radii = np.asarray(config["display_radii_m"], dtype=float)
        self.limits = np.deg2rad(np.asarray(config["illustrative_limits_degrees"], dtype=float))
        self.lengths = np.linalg.norm(self.offsets, axis=1)
        norm = np.linalg.norm(self.axes, axis=1)
        if (self.axes.shape != (6, 3) or self.offsets.shape != (6, 3) or self.base.shape != (3,)
                or self.zero.shape != (6,) or self.directions.shape != (6,) or self.radii.shape != (6,)
                or self.limits.shape != (6, 2) or np.any(norm <= 0) or np.any(self.lengths <= 0)
                or np.any(self.radii <= 0) or not np.isin(self.directions, (-1, 1)).all()
                or np.any(self.limits[:, 0] >= self.limits[:, 1])
                or not np.isfinite(np.r_[self.axes.ravel(), self.offsets.ravel(), self.base, self.zero,
                                         self.radii, self.limits.ravel()]).all()):
            raise ValueError("Invalid assumed arm geometry or display calibration.")
        self.axes /= norm[:, None]
        self.alignment = Rotation.from_quat(quaternions(self.offsets)).as_matrix()
        self.unit_scale = np.pi/180 if config["source_unit_assumption"] == "deg" else 1.

    def frames(self, values):
        q = values*self.unit_scale*self.directions + self.zero
        points = np.empty((len(values), 7, 3))
        points[:, 0] = self.base
        axes = np.empty((len(values), 6, 3))
        orientations = np.empty((len(values), 6, 3, 3))
        basis = np.broadcast_to(np.eye(3), (len(values), 3, 3)).copy()
        for i in range(6):
            basis = basis @ Rotation.from_rotvec(q[:, i, None]*self.axes[i]).as_matrix()
            axes[:, i] = basis @ self.offsets[i]
            orientations[:, i] = basis @ self.alignment[i]
            points[:, i+1] = points[:, i]+axes[:, i]
        return q, points, axes, orientations

    def inspect(self, values):
        q, points, axes, orientations = self.frames(values)
        collision = np.zeros(len(values), dtype=bool)
        for i in range(6):
            for j in range(i+2, 6):
                d2 = segment_distance_sq(points[:, i], axes[:, i], points[:, j], axes[:, j])
                collision |= d2 < (self.radii[i]+self.radii[j])**2
        floor_contact = (np.minimum(points[:, :-1, 2], points[:, 1:, 2])-self.radii < 0).any(axis=1)
        bounds = ((q < self.limits[:, 0]) | (q > self.limits[:, 1])).any(axis=1)
        centers = (points[:, 1:]+points[:, :-1])/2
        rotations = Rotation.from_matrix(orientations.reshape((-1,3,3))).as_quat().reshape((-1,6,4))
        return centers, rotations, bounds, collision, floor_contact


def segment_distance_sq(a, u, b, v):
    """Closest points on two closed segments, including parallel segments."""
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    def endpoint(x, origin, direction):
        delta = x-origin
        t = (dot(delta, direction)/dot(direction, direction)).clip(0., 1.)
        delta = delta-t[:, None]*direction
        return dot(delta, delta)

    distances = np.minimum.reduce([endpoint(a,b,v), endpoint(a+u,b,v),
                                   endpoint(b,a,u), endpoint(b+v,a,u)])
    delta = a-b
    uu, uv, vv = dot(u,u), dot(u,v), dot(v,v)
    xu, xv = dot(delta,u), dot(delta,v)
    den = uu*vv - uv**2
    active = den > np.finfo(float).eps*uu*vv
    s = np.divide(uv*xv - vv*xu, den, out=np.zeros_like(den), where=active)
    t = np.divide(uu*xv - uv*xu, den, out=np.zeros_like(den), where=active)
    within = active & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    gap = delta + s[:, None]*u - t[:, None]*v
    return np.where(within, np.minimum(distances, dot(gap,gap)), distances)


def quaternions(axes):
    """Orient each display cylinder's local +Z along its segment."""
    hats = axes/np.linalg.norm(axes, axis=1, keepdims=True)
    cross = np.cross([0.,0.,1.], hats)
    angles = np.arctan2(np.linalg.norm(cross,axis=1), hats[:,2])
    norm = np.linalg.norm(cross, axis=1, keepdims=True)
    direction = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 1e-12)
    direction[(norm[:,0] <= 1e-12) & (hats[:,2] < 0)] = (1,0,0)
    return Rotation.from_rotvec(direction*angles[:,None]).as_quat()


def world_file(arm, file, render_engine="ogre2"):
    def add(parent, tag, text, **attributes):
        node = ET.SubElement(parent, tag, attributes)
        node.text = str(text)
        return node

    def model(name, xyz, color, shape, dimensions, mark_radius=None):
        body = ET.SubElement(world, "model", name=name)
        add(body, "static", "true")
        add(body, "pose", " ".join(map(str, (*xyz,0,0,0))))
        link = ET.SubElement(body, "link", name="display")
        visual = ET.SubElement(link, "visual", name="solid")
        geometry = ET.SubElement(visual, "geometry")
        primitive = ET.SubElement(geometry, shape)
        for key, value in dimensions.items():
            add(primitive, key, value)
        material = ET.SubElement(visual, "material")
        add(material, "ambient", color)
        add(material, "diffuse", color)
        if mark_radius is not None:
            mark = ET.SubElement(link, "visual", name="roll_marker")
            add(mark, "pose", f"{mark_radius} 0 0 0 0 0")
            box = ET.SubElement(ET.SubElement(mark, "geometry"), "box")
            add(box, "size", "0.010 0.018 0.028")
            marker_color = ET.SubElement(mark, "material")
            add(marker_color, "ambient", "0.95 0.90 0.75 1")
            add(marker_color, "diffuse", "0.95 0.90 0.75 1")

    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name=WORLD)
    for name in ("physics", "user-commands", "scene-broadcaster"):
        class_name = "".join(part.capitalize() for part in name.split("-"))
        ET.SubElement(world, "plugin", filename=f"gz-sim-{name}-system", name=f"gz::sim::systems::{class_name}")
    physics = ET.SubElement(world, "physics", name="preview", type="ignored")
    add(physics, "max_step_size", .01)
    add(physics, "real_time_factor", 1)
    scene = ET.SubElement(world, "scene")
    add(scene, "ambient", "0.5 0.5 0.5 1")
    add(scene, "background", "0.83 0.87 0.92 1")
    gui = ET.SubElement(world, "gui")
    viewport = ET.SubElement(gui, "plugin", filename="MinimalScene", name="3D View")
    style = ET.SubElement(viewport, "gz-gui")
    add(style, "property", "false", type="bool", key="showTitleBar")
    add(style, "property", "docked", type="string", key="state")
    add(viewport, "engine", render_engine)
    add(viewport, "scene", "scene")
    add(viewport, "ambient_light", "0.62 0.62 0.62")
    add(viewport, "background_color", "0.83 0.87 0.92")
    add(viewport, "camera_pose", "-1.75 -1.9 1.65 0 0.365 0.826")
    for library in ("GzSceneManager", "InteractiveViewControl"):
        plug = ET.SubElement(gui, "plugin", filename=library, name=library)
        add(ET.SubElement(plug, "gz-gui"), "property", "false", type="bool", key="showTitleBar")
    sun = ET.SubElement(world, "light", name="sun", type="directional")
    add(sun, "direction", "-0.5 0.3 -1")
    add(sun, "diffuse", "0.9 0.9 0.9 1")
    add(sun, "cast_shadows", "true")
    model("preview_floor", (0,0,-.03), "0.38 0.41 0.45 1", "box", {"size": "8 8 .05"})
    model("preview_pedestal", (*arm.base[:2], arm.base[2]/2), "0.13 0.18 0.23 1", "cylinder",
          {"radius": ".10", "length": arm.base[2]})
    for i, name in enumerate(NAMES):
        model(name, (0,0,arm.base[2]+.13*i), COLORS[i], "cylinder",
              {"radius": arm.radii[i], "length": arm.lengths[i]}, mark_radius=arm.radii[i])
    tree = ET.ElementTree(sdf)
    ET.indent(tree)
    tree.write(file, encoding="utf-8", xml_declaration=True)
