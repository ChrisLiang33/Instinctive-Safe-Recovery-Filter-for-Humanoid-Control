"""Builds the plan starts file of plan_starts.py: the planner's safe plans as simulator states, with their joint angles.

The plans start from tipped robots and from hard states met in simulation. Plans that leap, with nothing on the floor
for more than 0.3 s, are left out. The steps:

    python -m safe_recovery.backup.plan_bank tips-csv hints.npz tips.csv
    python -m safe_recovery.safety_map.label tips joined.npz tips.csv --map map.pt --out tips_pool.npz
    python -m safe_recovery.backup.plan_bank build hints.npz hard_states.npz tips_pool.npz plan_starts.npz

  tips-csv          writes the start states of the safe tips in the planner's own 58 numbers. label.py tips turns them
                    into simulator states, with the pelvis velocity solved so that the momentum matches the planner's.
  build             joins the tips with the hard states and writes the starts file.
  hints.npz         from planner/python/plan_hints.py: one row per safe plan
  hard_states.npz   from planner/python/hard_states.py: the hard states as the simulator had them, matched to their
                    plans by episode, robot and snapshot

Saved, in the simulator's joint order: state (n, 59), q_ref (n, 81, 23), step (a foot that stands at the start lifts and
lands at least 10 cm away) and joints, as plan_starts.py reads them. Also, for the record: kind (0 tip, 1 hard state),
clip, episode, robot, snapshot, run_s, max_step, steps. build checks that each plan starts at its state's joint angles.
"""
import sys

import numpy as np

LEAP_S = 0.3           # s


def keep(h):
  """Mask of the plans without a leap, by two measures: flight_s, the total time without contact (it also catches
  several short hops), and flight, the longest stretch with 10 N or less on every contact."""
  return (h["flight_s"] <= LEAP_S) & (h["flight"] <= LEAP_S)


def tips_csv(hints, out):
  """Writes the start states of the safe tips without leaps: the planner's 35 state numbers and the 23 joint speeds."""
  h = np.load(hints)
  k = np.flatnonzero(np.char.startswith(h["clip"].astype(str), "tip_") & keep(h))
  x = h["x58"][k]
  header = ",".join([f"x{i}" for i in range(35)] + [f"v{i}" for i in range(23)])
  with open(out, "w") as f:
    f.write(header + "\n")
    for row in x:
      f.write(",".join(repr(float(v)) for v in row) + "\n")
  print(f"saved {out}: {len(k)} safe tips, leaps left out")


def build(hints, hard, tips_pool, out):
  """Joins the tips and the hard states with their plans into the starts file."""
  h = np.load(hints)
  hd = np.load(hard)
  tp = np.load(tips_pool)
  sim = [str(n) for n in hd["joint_names"]]
  plan = [str(n) for n in h["joints"]]
  to_sim = [plan.index(n) for n in sim]
  clip = h["clip"].astype(str)
  use = keep(h)
  tip = np.char.startswith(clip, "tip_")
  # the tips, in the order tips_csv wrote them
  kt = np.flatnonzero(tip & use)
  assert len(kt) == len(tp["state"]), f"{len(kt)} tips in the hints, {len(tp['state'])} in the pool: not the same tips"
  st_t = tp["state"].astype(np.float32)
  # the hard states, by episode, robot and snapshot
  at = {}
  for i, key in enumerate(zip(hd["episode"], hd["robot"], hd["snapshot"])):
    assert tuple(int(v) for v in key) not in at, f"two hard states share episode, robot and snapshot {key}"
    at[tuple(int(v) for v in key)] = i
  kh = np.flatnonzero(~tip & use)
  idx = np.array([at[(int(h["episode"][k]), int(h["robot"][k]), int(h["snapshot"][k]))] for k in kh])
  st_h = np.concatenate([hd["root_pos"][idx], hd["root_quat"][idx], hd["root_lin_vel_w"][idx], hd["root_ang_vel_w"][idx],
                         hd["joint_pos"][idx], hd["joint_vel"][idx]], 1).astype(np.float32)
  order = np.concatenate([kt, kh])
  state = np.concatenate([st_t, st_h])
  q_ref = h["q"][order][:, :, to_sim].astype(np.float32)
  gap = np.abs(q_ref[:, 0] - state[:, 13:36]).max(1)
  print(f"{len(order)} plan starts ({len(kt)} tips, {len(kh)} hard states; leaps left out {int((~use).sum())}); "
        f"the plans' first joint angles against the states': largest difference {gap.max():.2e} rad (tips {gap[:len(kt)].max():.2e})")
  assert gap.max() < 1e-3, "the plans do not start where the states are"
  step = h["fresh_steps"][order] > 0
  np.savez_compressed(out, state=state, q_ref=q_ref, step=step, joints=np.array(sim), kind=np.r_[np.zeros(len(kt), np.int64), np.ones(len(kh), np.int64)],
                      clip=clip[order], episode=h["episode"][order], robot=h["robot"][order], snapshot=h["snapshot"][order], run_s=h["run_s"][order],
                      max_step=h["max_step"][order], steps=h["fresh_steps"][order])
  print(f"saved {out}: {len(order)} starts, {int(step.sum())} with a step (tips {int(step[:len(kt)].sum())}, hard states {int(step[len(kt):].sum())})")


if __name__ == "__main__":
  {"tips-csv": tips_csv, "build": build}[sys.argv[1]](*sys.argv[2:])
