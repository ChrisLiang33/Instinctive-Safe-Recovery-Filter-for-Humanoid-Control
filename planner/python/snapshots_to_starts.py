"""Turn robot states recorded in the simulator into start files for the planner, one folder per episode.

    python planner/python/snapshots_to_starts.py <snapshots.npz> <run dir> [23|29]

snapshots.npz has a row per state: the root pose and velocity (root_pos, root_quat as w x y z, root_lin_vel_w,
root_ang_vel_w), joint_pos and joint_vel, and where the state comes from (episode, clip_id, robot, snapshot, clip_step,
episode_step, lost_for). joint_names, clips and step_dt describe the whole file. hard_states.py writes such a file.

The last argument is the number of joints: 23 locks the wrists at zero (default), 29 keeps them free.

<run dir>/e<episode>/ gets
  meta.csv              one row per state, in time: where it comes from, its root frame, and whether it is to be solved
  starts_<frame>.csv    the states to solve in that root frame (0, 45 or -45, see frames.py), 58 numbers a row: the 35
                        of robot.py and the joint speeds
A state that starts on the floor is not solved (solve = 0; on_floor_cm says how deep it is): a part that may not touch
the floor is already at or under it, so the state is unsafe whatever the plan. A state that suits no root frame is not
solved either.
"""
import os
import sys

import numpy as np
import pandas as pd
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
from robot import Robot, rotation_to_zyx
from frames import rank_frames
from start_states import floor_auto, state_from
from start_states import SOLE_REST


def main(src, out, joints="23"):
  d = np.load(src)
  names = [str(n) for n in d["joint_names"]]
  clips = [str(c) for c in d["clips"]]
  robot = Robot(lock_wrists=(str(joints) == "23"))
  keep = [names.index(j) for j in robot.joints]
  floor = floor_auto(Robot())
  shift = floor - SOLE_REST
  n_floor = len(robot.clear_names) - len(robot.pairs)
  dt = float(d["step_dt"])
  n35 = 12 + robot.nj
  header = ",".join([f"x{i}" for i in range(n35)] + [f"v{i}" for i in range(robot.nj)])
  totals = dict(states=0, solve=0, on_floor=0, no_frame=0)
  frames_all = {}
  for e in np.unique(d["episode"]):
    idx = np.where(d["episode"] == e)[0]
    rows, meta = [], []
    for i in idx:
      pos = d["root_pos"][i].astype(float) + np.array([0.0, 0.0, shift])
      w, x, y, z = d["root_quat"][i].astype(float)
      R = pin.Quaternion(w, x, y, z).normalized().toRotationMatrix()
      s = state_from(robot, pos, R, d["joint_pos"][i].astype(float)[keep], d["root_lin_vel_w"][i].astype(float), d["root_ang_vel_w"][i].astype(float),
                     d["joint_vel"][i].astype(float)[keep])
      frames = rank_frames(robot, s)
      robot.place(s[:n35])
      gap = robot.clearances(floor)
      under = float(-gap[:n_floor].min())               # m: how deep the lowest part that may not touch the floor is
      k = int(gap[n_floor:].argmin())
      on_floor = under >= 0.0
      frame = frames[0][1] if frames else None
      solve = (not on_floor) and frame is not None
      rows.append(s)
      meta.append(dict(episode=int(e), clip=clips[int(d["clip_id"][i])], robot=int(d["robot"][i]), snapshot=int(d["snapshot"][i]), clip_s=float(d["clip_step"][i]) * dt,
                       run_s=float(d["episode_step"][i]) * dt, lost_for_s=float(d["lost_for"][i]), pelvis_z=float(s[8]), pitch_deg=float(np.degrees(rotation_to_zyx(R)[1])),
                       com_speed=float(np.linalg.norm(s[:3])), frame=frame if frame is not None else "", solve=int(solve), on_floor_cm=100 * max(under, 0.0) if on_floor else 0.0,
                       on_floor_row=robot.clear_names[int(gap[:n_floor].argmin())] if on_floor else "", start_overlap_cm=100 * max(0.0, -float(gap[n_floor:].min())),
                       start_overlap_row=robot.clear_names[n_floor + k] if gap[n_floor + k] < 0 else ""))
    folder = os.path.join(out, f"e{int(e)}")
    os.makedirs(folder, exist_ok=True)
    m = pd.DataFrame(meta)
    m["file"], m["row"] = "", -1
    for frame in sorted(set(m.loc[m["solve"] == 1, "frame"])):
      pick = m.index[(m["solve"] == 1) & (m["frame"] == frame)]
      name = f"starts_{int(frame)}.csv"
      with open(os.path.join(folder, name), "w") as f:
        f.write(header + "\n")
        for n, j in enumerate(pick):
          f.write(",".join(repr(float(v)) for v in rows[j]) + "\n")
          m.loc[j, "file"], m.loc[j, "row"] = name, n
      frames_all[int(frame)] = frames_all.get(int(frame), 0) + len(pick)
    m.to_csv(os.path.join(folder, "meta.csv"), index=False)
    totals["states"] += len(m)
    totals["solve"] += int(m["solve"].sum())
    totals["on_floor"] += int((m["on_floor_row"] != "").sum())
    totals["no_frame"] += int((m["frame"] == "").sum())
  print(f"{totals['states']} states in {len(np.unique(d['episode']))} episodes: {totals['solve']} to solve, {totals['on_floor']} start on the floor (not solved), {totals['no_frame']} suit no root frame")
  print("to solve, by root frame:", frames_all)


if __name__ == "__main__":
  main(*sys.argv[1:4])
