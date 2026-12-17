# The recovery planner: one executable, built in a ROS 2 workspace that holds OCS2 and wb_humanoid_mpc.
cmake_minimum_required(VERSION 3.16)
project(recovery_planner)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ocs2_core REQUIRED)
find_package(ocs2_oc REQUIRED)
find_package(ocs2_sqp REQUIRED)
find_package(ocs2_centroidal_model REQUIRED)
find_package(ocs2_pinocchio_interface REQUIRED)
find_package(humanoid_common_mpc REQUIRED)
find_package(humanoid_centroidal_mpc REQUIRED)
find_package(pinocchio REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Boost REQUIRED COMPONENTS system filesystem log log_setup)

add_executable(recovery_planner src/recovery_planner.cpp)
ament_target_dependencies(recovery_planner
  ocs2_core ocs2_oc ocs2_sqp ocs2_centroidal_model ocs2_pinocchio_interface
  humanoid_common_mpc humanoid_centroidal_mpc pinocchio)
target_link_libraries(recovery_planner Eigen3::Eigen ${Boost_LIBRARIES})
target_compile_options(recovery_planner PUBLIC ${OCS2_CXX_FLAGS} -Wno-invalid-partial-specialization)
install(TARGETS recovery_planner DESTINATION lib/${PROJECT_NAME})
ament_package()
