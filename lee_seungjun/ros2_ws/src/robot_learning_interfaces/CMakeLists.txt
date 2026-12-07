cmake_minimum_required(VERSION 3.16)
project(robot_learning_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/JointVector.msg"
  "msg/RawPoint.msg"
  "msg/RawTrajectory.msg"
  "msg/PostureCandidate.msg"
  "msg/Selection.msg"
  "msg/Validation.msg"
  "msg/PlaybackState.msg"
  "msg/PlaybackReport.msg"
  "srv/GeneratePosture.srv"
  "srv/GenerateTrajectory.srv"
  "srv/ValidateTrajectory.srv"
  "action/RunObjectMotion.action"
  "action/ReplayTrajectory.action"
  DEPENDENCIES builtin_interfaces std_msgs
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
