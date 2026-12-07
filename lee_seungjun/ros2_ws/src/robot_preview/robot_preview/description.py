"""Build RViz geometry from the same display calibration as Gazebo."""

import xml.etree.ElementTree as ET

from gazebo_preview_geometry import COLORS, NAMES
from scipy.spatial.transform import Rotation

from .common import WORLD_FRAME


def urdf(arm):
    def xyz(values):
        return " ".join(str(float(value)) for value in values)

    def joint(name, parent, child, origin, axis=None):
        element = ET.SubElement(robot, "joint", name=name, type="fixed" if axis is None else "continuous")
        ET.SubElement(element, "parent", link=parent)
        ET.SubElement(element, "child", link=child)
        ET.SubElement(element, "origin", xyz=xyz(origin), rpy="0 0 0")
        if axis is not None:
            ET.SubElement(element, "axis", xyz=xyz(axis))

    def cylinder(link, origin, rpy, radius, length, color):
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", xyz=xyz(origin), rpy=xyz(rpy))
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "cylinder", radius=str(radius), length=str(length))
        ET.SubElement(ET.SubElement(visual, "material", name=f"{link.attrib['name']}_color"), "color", rgba=color)

    robot = ET.Element("robot", name="aihub_assumed_preview")
    ET.SubElement(robot, "link", name=WORLD_FRAME)
    base = ET.SubElement(robot, "link", name="preview_base_link")
    cylinder(base, (0., 0., -arm.base[2]/2), (0., 0., 0.), .10, arm.base[2], "0.13 0.18 0.23 1")
    joint("preview_world_joint", WORLD_FRAME, "preview_base_link", arm.base)
    parent, origin = "preview_base_link", (0., 0., 0.)
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        link = ET.SubElement(robot, "link", name=name)
        # URDF link frame is the joint origin. SDF cylinder pose is offset to its center.
        with_rotation = Rotation.from_matrix(arm.alignment[i]).as_euler("xyz", suppress_warnings=True)
        cylinder(link, arm.offsets[i]/2, with_rotation, arm.radii[i], arm.lengths[i], color)
        joint(arm.order[i], parent, name, origin, arm.axes[i])
        parent, origin = name, arm.offsets[i]
    ET.SubElement(robot, "link", name="preview_tool_link")
    joint("preview_tool_joint", parent, "preview_tool_link", origin)
    return ET.tostring(robot, encoding="unicode")
