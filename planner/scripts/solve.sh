#!/bin/bash
# Solve every row of a start file.
#   source planner/env.sh
#   bash planner/scripts/solve.sh <starts.csv> [rounds=300] [threads=1] [plan.csv]
# With a plan file name, the plan of row k is written to plan_<k>.csv. The derivative code is generated and compiled on
# the first run of each chart, which takes some minutes.
: "${PLANNER_ROOT:?source planner/env.sh first}"
starts=$(realpath "${1:?a start file}"); rounds=${2:-300}; threads=${3:-1}; dump=${4:+$(realpath -m "$4")}
export OMP_NUM_THREADS=$threads
source /opt/ros/jazzy/setup.bash
source "$PLANNER_BASE/install/setup.bash"
source "$PLANNER_WS/install/setup.bash"
mkdir -p "$WORKDIR" && cd "$WORKDIR"
"$PLANNER_WS/install/recovery_planner/lib/recovery_planner/recovery_planner" "$TASK" "$URDF" "$REF" "$starts" "$rounds" "$threads" $dump
