"""Bring up one isolated headless cell with a controller and MoveIt planning services."""
import os
from pathlib import Path

import yaml
import xacro
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def static_tf(parent, child, x=0., y=0., z=0., roll=0., pitch=0., yaw=0.):
    return Node(package="tf2_ros", executable="static_transform_publisher", name=f"tf_{child}", arguments=[
        "--x", str(x), "--y", str(y), "--z", str(z), "--roll", str(roll), "--pitch", str(pitch), "--yaw", str(yaw),
        "--frame-id", parent, "--child-frame-id", child], parameters=[{"use_sim_time": True}])


def start(context):
    share = Path(get_package_share_directory("suction_sim"))
    lib = Path(get_package_prefix("suction_sim")) / "lib"
    controller_file = share / "config/controllers.yaml"
    urdf = xacro.process_file(str(share / "description/arm.urdf.xacro"),
                             mappings={"controllers": str(controller_file)}).toxml()
    srdf = (share / "config/arm.srdf").read_text()
    description = {"robot_description": urdf, "robot_description_semantic": srdf, "use_sim_time": True}
    planning = yaml.safe_load((share / "config/moveit.yaml").read_text())
    world = share / "worlds/suction_cell.sdf"
    gz = ["gz", "sim", "-s", "-r", "-v", "3", "--seed", LaunchConfiguration("seed").perform(context)]
    if LaunchConfiguration("egl").perform(context).lower() == "true":
        gz.append("--headless-rendering")
    gz.append(str(world))
    prefixes = [str(lib), os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", "")]
    return [
        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", os.pathsep.join(prefixes)),
        ExecuteProcess(cmd=gz, output="screen", name="gazebo_cell"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[description]),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             parameters=[{"config_file": str(share / "config/bridges.yaml"), "use_sim_time": True}]),
        static_tf("world", "product_camera_link", .49, 0., 1.32, pitch=1.57079632679),
        static_tf("product_camera_link", "product_camera_optical_frame", roll=-1.57079632679, yaw=-1.57079632679),
        static_tf("world", "robot_camera_link", .95, -1.07, .93, pitch=.19, yaw=2.10),
        static_tf("robot_camera_link", "robot_camera_optical_frame", roll=-1.57079632679, yaw=-1.57079632679),
        TimerAction(period=3., actions=[
            Node(package="ros_gz_sim", executable="create", arguments=["-world", "suction_cell", "-name",
                "suction_surrogate", "-param", "robot_description"], parameters=[description])]),
        TimerAction(period=5., actions=[
            Node(package="controller_manager", executable="spawner", arguments=[
                "joint_state_broadcaster", "arm_controller", "--controller-manager-timeout", "45"])]),
        Node(package="moveit_ros_move_group", executable="move_group", output="screen", parameters=[description, planning]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(share / "rviz/cell.rviz")],
             parameters=[description], condition=IfCondition(LaunchConfiguration("rviz"))),
    ]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("seed", default_value="410"),
                              DeclareLaunchArgument("egl", default_value="true"),
                              DeclareLaunchArgument("rviz", default_value="false"), OpaqueFunction(function=start)])
