"""Make start states of a standing robot that tips over, in five directions, as the episodes of a labelling run.

    python planner/python/tip_starts.py <run dir> [first=20] [last=45] [step=1]

The last three are the tip angles in degrees. A tip is the standing robot held rigid and turned about the edge of its
support by the tip angle. It moves as a rigid body that tipped from rest: released 2 degrees past the balance point,
with the speed that the drop of its centre of mass gives.

The directions are forward, forward-left, left, right and forward-right. The edge is made of the sole corners within
1 cm of the farthest one in that direction: the four front corners for a forward tip, the two outer corners of the left
sole for a left one, the left sole's front outer corner for a forward-left one.

Each direction is one episode, e0 to e4, with its tips in order of angle, so that the plan of one tip can serve as the
guess for the next (G1_TWO_TRIES). Each episode folder gets the files that snapshots_to_starts.py also writes: meta.csv
(here clip is tip_<direction>, run_s the angle in degrees and snapshot ten times it) and starts_<frame>.csv per root
frame (frames.py). Solve the run with planner/scripts/label_states.sh.
"""
import os
import sys

import numpy as np
import pandas as pd
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
from robot import CORNERS, G, Robot, rotation_to_zyx, zyx_to_rotation
from frames import rank_frames
from start_states import floor_auto, home_pose, settle, state_from

DIRECTIONS = (("forward", 0.0), ("forward_left", 45.0), ("left", 90.0), ("right", -90.0), ("forward_right", -45.0))
RELEASE_DEG = 2.0      # degrees past the balance point: where the robot is let go, at rest
EDGE = 0.01            # m: sole corners this close to the farthest one make the edge


def tip_states(robot, floor, psi_deg, degrees):
  """The tips toward psi_deg (0 forward, 90 left) at each angle in degrees. A row is (angle, the 58 numbers of the state,
  the spin in rad/s, the angle of the centre of mass from the edge when standing, in degrees, negative inside)."""
  stand = settle(robot, home_pose(robot), floor)
  places, com = robot.place(stand)
  d = np.array([np.cos(np.radians(psi_deg)), np.sin(np.radians(psi_deg)), 0.0])
  a = np.cross([0.0, 0.0, 1.0], d)                        # turning about a moves the head toward d
  corners = np.array([places[c][0] + places[c][1] @ o for c in (0, 1) for o in CORNERS])
  p = corners @ d
  pivot = corners[p >= p.max() - EDGE].mean(0)
  pivot[2] = floor
  arm = com - pivot
  arm_d, arm_z = float(arm @ d), float(arm[2])
  phi0 = np.arctan2(arm_d, arm_z)                         # rad: how far the centre of mass is past the edge (negative: inside)
  L = np.hypot(arm_d, arm_z)
  q = robot.q(stand)
  pin.ccrba(robot.model, robot.data, q, np.zeros(robot.model.nv))
  I_a = float(a @ robot.data.Ig.inertia @ a) + robot.mass * L * L
  R0 = zyx_to_rotation(*stand[9:12])
  rows = []
  for deg in degrees:
    th = np.radians(deg)
    Rt = pin.exp3(a * th)
    pos = pivot + Rt @ (stand[6:9] - pivot)
    phi = phi0 + th
    drop = np.cos(np.radians(RELEASE_DEG)) - np.cos(phi)
    omega = np.sqrt(2 * robot.mass * G * L * drop / I_a) if phi > np.radians(RELEASE_DEG) else 0.0
    w = omega * a
    rows.append((deg, state_from(robot, pos, Rt @ R0, stand[12:12 + robot.nj], np.cross(w, pos - pivot), w, np.zeros(robot.nj)), omega, np.degrees(phi0)))
  return rows


def main(out, first=20.0, last=45.0, step=1.0):
  robot = Robot()
  floor = floor_auto(robot)
  n35 = 12 + robot.nj
  n_floor = len(robot.clear_names) - len(robot.pairs)
  header = ",".join([f"x{i}" for i in range(n35)] + [f"v{i}" for i in range(robot.nj)])
  degrees = np.arange(float(first), float(last) + 1e-9, float(step))
  for e, (name, psi) in enumerate(DIRECTIONS):
    rows = tip_states(robot, floor, psi, degrees)
    meta, states = [], []
    for deg, s, omega, phi0 in rows:
      frames = rank_frames(robot, s)
      robot.place(s[:n35])
      gap = robot.clearances(floor)
      under = float(-gap[:n_floor].min())
      k = int(gap[n_floor:].argmin())
      on_floor = under >= 0.0
      frame = frames[0][1] if frames else None
      solve = (not on_floor) and frame is not None
      states.append(s)
      meta.append(dict(episode=e, clip=f"tip_{name}", robot=e, snapshot=int(round(deg * 10)), clip_s=0.0, run_s=float(deg), lost_for_s=0.0, pelvis_z=float(s[8]),
                       pitch_deg=float(np.degrees(rotation_to_zyx(zyx_to_rotation(*s[9:12]))[1])), com_speed=float(np.linalg.norm(s[:3])),
                       frame=frame if frame is not None else "", solve=int(solve), on_floor_cm=100 * max(under, 0.0) if on_floor else 0.0,
                       on_floor_row=robot.clear_names[int(gap[:n_floor].argmin())] if on_floor else "", start_overlap_cm=100 * max(0.0, -float(gap[n_floor:].min())),
                       start_overlap_row=robot.clear_names[n_floor + k] if gap[n_floor + k] < 0 else ""))
    folder = os.path.join(out, f"e{e}")
    os.makedirs(folder, exist_ok=True)
    m = pd.DataFrame(meta)
    m["file"], m["row"] = "", -1
    for frame in sorted(set(m.loc[m["solve"] == 1, "frame"])):
      pick = m.index[(m["solve"] == 1) & (m["frame"] == frame)]
      fname = f"starts_{int(frame)}.csv"
      with open(os.path.join(folder, fname), "w") as f:
        f.write(header + "\n")
        for n, j in enumerate(pick):
          f.write(",".join(repr(float(v)) for v in states[j]) + "\n")
          m.loc[j, "file"], m.loc[j, "row"] = fname, n
    m.to_csv(os.path.join(folder, "meta.csv"), index=False)
    print(f"e{e} tip_{name}: edge angle {rows[0][3]:+.1f} deg, {len(m)} tips {degrees[0]:g} to {degrees[-1]:g}, {int(m['solve'].sum())} to solve, "
          f"frames {m['frame'].value_counts().to_dict()}, spin at {degrees[0]:g} / {degrees[-1]:g} deg: {rows[0][2]:.2f} / {rows[-1][2]:.2f} rad/s, "
          f"pelvis {m['pelvis_z'].iloc[0]:.3f} / {m['pelvis_z'].iloc[-1]:.3f} m")


if __name__ == "__main__":
  main(*sys.argv[1:5])
