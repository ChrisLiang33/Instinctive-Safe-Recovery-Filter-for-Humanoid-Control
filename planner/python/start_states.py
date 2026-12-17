"""Build start states for the planner.

state_from   the planner's 58 numbers (the 35 of robot.py, then the 23 joint speeds) from a pose and its velocities, for
             example a state read from the simulator
home_pose    the standing pose of the robot in the simulator, as 35 numbers
settle       lower or raise a pose until the springs of the floor carry the robot's weight
floor_auto   the height of the floor's surface, as the planner sets it with G1_FLOOR=auto

The planner's floor is a spring floor: each contact point is pushed up by G1_K times how deep it sinks, smoothed over
G1_W around the surface. K and W here must match planner/env.sh.
"""
import os
import re

import numpy as np

from robot import G, rotation_to_zyx

HERE = os.path.dirname(os.path.abspath(__file__))
K, W, WF = 10000.0, 0.002, 1.0          # the spring floor: N/m per point, m, and N (the clip at zero force is smoothed over 1 N)
HOME = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2, "shoulder_pitch": 0.35, "elbow": 0.87}   # rad, mjlab's home pose of the G1
HOME_ROLL = {"left_shoulder_roll_joint": 0.18, "right_shoulder_roll_joint": -0.18}
SOLE_REST = 0.00387      # m: how deep a sole corner sinks under a standing robot (eight corners, 40.9 N each)

def softplus(y):
  return np.maximum(y, 0.0) + np.log1p(np.exp(-np.abs(y)))


def carried(heights):
  """The total force (N) of the springs under points at rest at these heights (m) above the floor's surface."""
  f = K * W * softplus(-np.asarray(heights) / W)
  return float(np.where(f <= 0, 0.0, np.where(f >= WF, f - 0.5 * WF, f * f / (2 * WF))).sum())


def point_heights(robot, x):
  """The height (m) of every spring point's lowest point: the eight corners of the soles, then the hand's ball."""
  return np.concatenate(robot.point_bottoms(x))


def floor_auto(robot):
  """The height (m) of the floor's surface at which the reference standing pose (planner/model/reference.info) rests on the
  springs. The planner does the same with G1_FLOOR=auto."""
  text = open(os.path.join(HERE, "..", "model", "reference.info")).read()
  height = float(re.search(r"defaultBaseHeight\s+([0-9.eE+-]+)", text).group(1))
  block = text[text.index("defaultJointState"):]
  joints = [float(v) for v in re.findall(r"\(\d+,0\)\s+([0-9.eE+-]+)", block[:block.index("}")])]
  x = np.concatenate([np.zeros(8), [height, 0, 0, 0], joints])
  z = point_heights(robot, x)
  lo, hi = -0.05, 0.05
  for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if carried(z - mid) < robot.mass * G else (lo, mid)
  return 0.5 * (lo + hi)


def settle(robot, x, floor, share=1.0):
  """Move the robot up or down until the springs carry `share` of its weight. The pose and its tilt stay as given."""
  x = x.copy()
  z = point_heights(robot, x) - floor
  lo, hi = -0.5, 0.5                      # shift of the whole robot; the carried weight falls as it rises
  for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if carried(z + mid) > share * robot.mass * G else (lo, mid)
  x[8] += 0.5 * (lo + hi)
  return x


def home_pose(robot):
  """The simulator's standing pose at rest, as 35 numbers, with the pelvis at 0.8 m (use settle to put it on the floor)."""
  q = np.zeros(robot.nj)
  for j, name in enumerate(robot.joints):
    for key, value in HOME.items():
      if name.endswith(key + "_joint"):
        q[j] = value
    q[j] = HOME_ROLL.get(name, q[j])
  return np.concatenate([np.zeros(8), [0.8, 0.0, 0.0, 0.0], q])


def state_from(robot, pos, R, joints, v_world, w_world, vj):
  """The 58 numbers of a pose that moves. pos (m) and R are the pelvis's position and rotation, v_world (m/s) and w_world
  (rad/s) its velocity and spin in world axes, vj (rad/s) the joint speeds."""
  x = np.concatenate([np.zeros(6), pos, rotation_to_zyx(R), joints])
  q = robot.q(x)
  v = np.concatenate([R.T @ v_world, R.T @ w_world, vj])       # the free-flyer's velocity is in the pelvis's own frame
  x[:6] = robot.momentum(q, v)
  return np.concatenate([x, vj])
