import os
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from robot_preview.common import EDA, mapping
from robot_preview.description import urdf


TF_REMAPS = [("/tf", "/preview/tf"), ("/tf_static", "/preview/tf_static")]
BAG_TOPICS = [
    "selected_object", "raw_trajectory", "generated_trajectory", "joint_states", "gazebo_link_poses",
    "validation_result", "diagnostics", "playback_status", "playback_result", "tf", "tf_static", "robot_description", "markers",
]


def nodes(context):
    config = Path(get_package_share_directory("robot_preview")) / "config"
    value = lambda name: LaunchConfiguration(name).perform(context)
    path = value("mapping_path")
    arm, _ = mapping(path)
    output = value("output_dir")
    config_file = value("config")
    gui = ParameterValue(LaunchConfiguration("gui"), value_type=bool)

    def preview(executable, parameters=(), condition=None):
        return Node(package="robot_preview", executable=executable, namespace="preview", output="screen",
                    parameters=[config_file, *parameters], condition=condition, sigterm_timeout="8")

    return [
        preview("posture_generator", ({"model_path": value("model_path"), "ml_python": value("ml_python"),
                                       "ml_site_packages": value("ml_site_packages")},)),
        preview("trajectory_generator"),
        preview("trajectory_validator", ({"mapping_path": path},)),
        preview("gazebo_replay", ({"mapping_path": path, "archive_path": value("archive_path"),
                                  "output_dir": output, "gui": gui},)),
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace="preview", output="screen",
             parameters=[{"robot_description": urdf(arm), "publish_frequency": 100.0}], remappings=TF_REMAPS),
        Node(package="rviz2", executable="rviz2", namespace="preview", output="screen", remappings=TF_REMAPS,
             condition=IfCondition(LaunchConfiguration("rviz")), arguments=["-d", str(config / "preview.rviz")],
             additional_env={"LIBGL_ALWAYS_SOFTWARE": "1", "GALLIUM_DRIVER": "llvmpipe", "LP_NUM_THREADS": "2"}),
        preview("preview_controls", condition=IfCondition(LaunchConfiguration("controls"))),
        ExecuteProcess(cmd=["ros2", "bag", "record", "-s", value("storage"), "-o", str(Path(output) / "bag"),
                            "--qos-profile-overrides-path", str(config / "bag_qos.yaml"), "--topics",
                            *(f"/preview/{name}" for name in BAG_TOPICS)], output="screen",
                       condition=IfCondition(LaunchConfiguration("record"))),
    ]


def generate_launch_description():
    config = Path(get_package_share_directory("robot_preview")) / "config"
    output = EDA.parent / "ros2_ws/runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args = {
        "gui": "true", "controls": "true", "rviz": "false", "record": "false", "storage": "mcap",
        "config": str(config / "preview.yaml"), "output_dir": str(output),
        "mapping_path": str(EDA / "gazebo_preview_mapping.json"),
        "model_path": str(EDA), "archive_path": str(EDA / "object_motion_results"),
        "ml_python": os.getenv("ROKEY_PREVIEW_ML_PYTHON", str(Path.home() / "venvs/ai/bin/python3")),
        "ml_site_packages": os.getenv("ROKEY_PREVIEW_ML_SITE", str(EDA.parent / ".venv/lib/python3.12/site-packages")),
    }
    return LaunchDescription([*(DeclareLaunchArgument(key, default_value=val) for key, val in args.items()),
                              OpaqueFunction(function=nodes)])
