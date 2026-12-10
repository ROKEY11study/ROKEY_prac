cmake_minimum_required(VERSION 3.16)
project(suction_sim)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(gz_sim_vendor REQUIRED)
find_package(gz-sim8 REQUIRED)
find_package(gz_transport_vendor REQUIRED)
find_package(gz-transport13 REQUIRED)

add_library(suction_contact_system SHARED src/suction_contact_system.cpp)
target_compile_features(suction_contact_system PRIVATE cxx_std_17)
target_link_libraries(suction_contact_system PRIVATE gz-sim8::gz-sim8 gz-transport13::gz-transport13)
install(TARGETS suction_contact_system LIBRARY DESTINATION lib)
ament_python_install_package(suction_sim)
install(PROGRAMS scripts/perception_node scripts/episode scripts/smoke scripts/controller_recovery scripts/task_services DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch description worlds rviz DESTINATION share/${PROJECT_NAME})

ament_package()
