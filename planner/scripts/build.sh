#!/bin/bash
# Build the planner as a ROS 2 workspace on top of a workspace that holds OCS2 and wb_humanoid_mpc.
#   source planner/env.sh && bash planner/scripts/build.sh
# Run it where ROS 2 Jazzy is installed (for example in the dev container of wb_humanoid_mpc).
# Delete $PLANNER_WS/generated after any change to the dynamics or the rules.
set -e
: "${PLANNER_ROOT:?source planner/env.sh first}"
mkdir -p "$PLANNER_WS/src"
rm -rf "$PLANNER_WS/src/recovery_planner"
cp -r "$PLANNER_ROOT/recovery_planner" "$PLANNER_WS/src/"
source /opt/ros/jazzy/setup.bash
source "$PLANNER_BASE/install/setup.bash"
export CPATH=/opt/ros/jazzy/include/urdfdom_headers LIBRARY_PATH=/opt/ros/jazzy/lib/x86_64-linux-gnu
cd "$PLANNER_WS"
colcon build --packages-select recovery_planner --event-handlers console_cohesion+ \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD_REQUIRED=ON \
  -DCMAKE_CXX_FLAGS='-DBOOST_MPL_LIMIT_LIST_SIZE=30 -DBOOST_MPL_LIMIT_VECTOR_SIZE=30 -DBOOST_MPL_CFG_NO_PREPROCESSED_HEADERS -DBOOST_FUSION_INVOKE_MAX_ARITY=10 -DBOOST_FUSION_INVOKE_PROCEDURE_MAX_ARITY=10 -DBOOST_FUSION_INVOKE_FUNCTION_OBJECT_MAX_ARITY=10 -isystem /opt/ros/jazzy/include/pinocchio/deprecated'
ls "$PLANNER_WS/install/recovery_planner/lib/recovery_planner/"
