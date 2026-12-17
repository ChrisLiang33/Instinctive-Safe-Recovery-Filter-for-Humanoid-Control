"""Make the tipping states that the safety map trains on: 24 directions and every whole degree from 5 to 65.

    python planner/python/tip_starts_training.py <tips.csv> <tips_meta.csv>

The tips are built as in tip_starts.py, every 15 degrees of direction (0 forward, 90 left). Ten forward tips, 15 to 60
degrees in steps of 5, are left out so that they can serve as test states.

tips.csv       one planner state per row (x0..x34, v0..v22), for `label.py tips` in safe_recovery/safety_map
tips_meta.csv  per row the direction psi (degrees), the angle (degrees), tip (the angle as a whole number) and the spin
               omega (rad/s); label.py tips reads it with --labels, and add_tips.py reads it too
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from robot import Robot
from start_states import floor_auto
from tip_starts import tip_states

TEST = set(range(15, 61, 5))          # degrees: the forward tips kept for testing


def main(out, meta_out):
  robot = Robot()
  floor = floor_auto(robot)
  n35 = 12 + robot.nj
  header = ",".join([f"x{i}" for i in range(n35)] + [f"v{i}" for i in range(robot.nj)])
  rows, meta = [], []
  for psi in np.arange(0.0, 360.0, 15.0):
    degrees = [d for d in range(5, 66) if not (psi == 0.0 and d in TEST)]
    for deg, s, omega, phi0 in tip_states(robot, floor, float(psi if psi <= 180.0 else psi - 360.0), np.array(degrees, float)):
      rows.append(s)
      meta.append((float(psi), float(deg), int(round(deg)), float(omega)))
  with open(out, "w") as f:
    f.write(header + "\n")
    for s in rows:
      f.write(",".join(repr(float(v)) for v in s) + "\n")
  with open(meta_out, "w") as f:
    f.write("psi,angle,tip,omega\n")
    for m in meta:
      f.write(f"{m[0]!r},{m[1]!r},{m[2]},{m[3]!r}\n")
  print(f"{len(rows)} tips in {len(set(m[0] for m in meta))} directions, 5 to 65 degrees; the ten forward test tips left out; wrote {out}, {meta_out}")


if __name__ == "__main__":
  main(*sys.argv[1:3])
