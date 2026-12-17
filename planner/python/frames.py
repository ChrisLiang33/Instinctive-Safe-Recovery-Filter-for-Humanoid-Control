"""Pick the root frame a start state is solved in.

The planner writes the attitude of its root frame as yaw, pitch and roll, which break down at a pitch of 90 degrees. To
plan from any lean, the root frame can be the pelvis frame pitched back by 0, 45 or -45 degrees (PLANNER_TILT, the chart
in planner/env.sh). A frame suits a start when the pelvis is far from that frame's breakdown, now and while the robot
keeps turning.

rank_frames(robot, x58) lists the frames that suit a start, best first.
"""
import numpy as np

from robot import zyx_to_rotation

TILTS = (0, 45, -45)
LOOK = 0.3      # s: how far ahead the pelvis's turning is followed
INSIDE = 60.0   # degrees: a start must be this close to a frame's centre to be solved in it (the solver's guard is 69)

def frame_pitch(R, tilt_deg):
  """How far the pelvis attitude R is pitched from the centre of the frame with this tilt, in degrees. Yaw, pitch and roll
  fold at 90 degrees of pitch: a pelvis pitched by 130 degrees reads as pitch 50 with yaw and roll turned by 180. This
  undoes the fold, which a roll past 90 degrees marks, so 130 stays 130 and lies past the frame's breakdown."""
  root = R @ zyx_to_rotation(0.0, -np.radians(tilt_deg), 0.0)
  pitch = float(np.degrees(np.arcsin(np.clip(-root[2, 0], -1.0, 1.0))))
  folded = root[2, 2] < 0.0                    # the cosine of the frame's roll (times that of its pitch, which is positive)
  return float(np.sign(pitch) * (180.0 - abs(pitch))) if folded and abs(pitch) > 1e-9 else (180.0 if folded else pitch)


def rotation_of(w):
  """The rotation by the vector w (rad), world axes."""
  angle = float(np.linalg.norm(w))
  if angle < 1e-12:
    return np.eye(3)
  k = w / angle
  K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
  return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rank_frames(robot, x58):
  """The frames a start (the 35 numbers, then the joint speeds) can be solved in, best first. A row is (the larger of the
  two pitches, tilt, the pitch now, the pitch LOOK seconds ahead), in degrees, with the pelvis turning on as it does now."""
  n = 12 + robot.nj                         # 35 with the wrists locked
  x, vj = x58[:n], x58[n:n + robot.nj]
  R = zyx_to_rotation(*x[9:12])
  _, v, _ = robot.velocity(x, vj)
  ahead = rotation_of(R @ v[3:6] * LOOK) @ R         # the pelvis's spin is in its own axes
  rows = []
  for tilt in TILTS:
    now, then = frame_pitch(R, tilt), frame_pitch(ahead, tilt)
    if abs(now) <= INSIDE:
      rows.append((max(abs(now), abs(then)), tilt, now, then))
  return sorted(rows)
