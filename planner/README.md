# The recovery planner

Trajectory optimization of fall recoveries. From a start state, usually a fall, it looks for a motion that ends in the three-point stance: both
feet and the right hand on the floor, at rest. There is no contact schedule. The floor is a spring and damper, so when and where to touch is part of
the solution.

**You do not need this to run or train the filter.** The plans only seed some of the backup policy's training starts (stage B in [docs/training.md](../docs/training.md)).

```
recovery_planner/     the planner: one C++ program on OCS2
model/                robot files, motor limits, collision shapes, solver settings
seeds/stand.csv       the plan of the standing robot, the first guess of every solve
env.sh                every setting, with a comment
scripts/              build, solve, label
python/               make start states, score plans, gather labels
wb_humanoid_mpc.patch the change to wb_humanoid_mpc that the planner needs
```

## Build

You need ROS 2 Jazzy, OCS2 and [wb_humanoid_mpc](https://github.com/manumerous/wb_humanoid_mpc). Its dev container has all of it.

wb_humanoid_mpc knows two contacts, the feet. The planner needs a third one, the hand. The patch adds it. We used commit `6fb34bb`.

```bash
mkdir -p ~/wb_ws/src && cd ~/wb_ws/src
git clone --recurse-submodules https://github.com/manumerous/wb_humanoid_mpc.git
cd wb_humanoid_mpc && git checkout 6fb34bb && git submodule update --init --recursive
git apply <this repository>/planner/wb_humanoid_mpc.patch
```

Build that workspace as its own README says. The patch is made for this planner and may break the stock walking controllers, so keep it apart from any other copy. Then:

```bash
export PLANNER_BASE=~/wb_ws PLANNER_WS=~/recovery_planner_ws
source planner/env.sh
bash planner/scripts/build.sh
```

The Python tools need NumPy, pandas and [Pinocchio](https://github.com/stack-of-tasks/pinocchio).

## Solve

```bash
source planner/env.sh
python planner/python/tip_starts.py runs/tips 20 45
bash planner/scripts/label_states.sh runs/tips/e0 runs/tips_plans
python planner/python/gather_run.py runs/tips
```

This makes tipping robots in five directions, solves the forward ones and scores the plans. `label_states.sh` handles one episode folder. Episodes are independent, so run them
as separate jobs on a cluster. The first run of each chart generates and compiles derivative code, which takes some minutes.

To solve a start file directly:

```bash
bash planner/scripts/solve.sh starts.csv 300 4 plans/plan.csv
```

## Read the result

- A **state** is 35 numbers: momentum per unit mass (6), pelvis position (3), pelvis yaw, pitch and roll (3), and 23 joint angles. A start row can add the 23 joint speeds.
- The **fine** is the sum of every broken rule along a plan. Fine 0 means that no rule is broken.
- A state is **safe** when a plan has fine 0, stays inside its chart, and an exact replay of its forces lands within 2 cm.
- A **chart** is the frame in which the attitude is written. `PLANNER_TILT` picks 0, 45 or -45 degrees. `label_states.sh` picks it for you.

`python/score.py` is a second implementation of the rules, separate from the solver, and gives the final verdict.
