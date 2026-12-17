"""Extract joint-angle hints from the plans of a run's safe states. They seed training starts of the backup policy.

    python planner/python/plan_hints.py <run dir> <plans dir> <out.npz> [--workers 4]

<run dir> is a finished labelling run: labels.csv (gather_run.py), and meta.csv and starts_<frame>.csv per episode.
<plans dir> holds its plans, one archive e<episode>.tar.gz per episode (planner/scripts/label_states.sh).

For every safe state the script reads the plan its label came from and saves:
  q, pelvis, soles, loaded   the plan every 0.02 s, the simulator's control step: joint angles, the pelvis's height,
                             yaw, pitch and roll, the soles' positions, and which contacts carry weight
  lifts, steps, flight, ...  what the feet do in the plan (see analyse)
  x58                        the start state as the planner had it
  episode, robot, snapshot,  which state it is, so that its simulator state can be found again
  clip, run_s, frame, ...    (safe_recovery/backup/plan_bank.py)
"""
import argparse
import io
import os
import tarfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from robot import Robot

LOAD = 10.0        # N: a contact with more force than this is loaded
MIN_OFF = 0.05     # s: a sole off the floor for less than this is not a lift
LIFT_M = 0.02      # m: nor is one that stays lower than this
STEP_M = 0.10      # m: a lift that lands at least this far away is a step
EVERY = 2          # plan moments (0.01 s) per saved moment (0.02 s, the simulator's control step)
_robot = None

def runs(mask):
  """The True stretches of a 1-d bool array, as (start, end) with the end left out."""
  m = np.concatenate([[False], mask, [False]]).astype(int)
  d = np.diff(m)
  return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def analyse(d):
  """What the feet do in a plan d (a DataFrame), and the plan itself at every EVERY-th moment.

  A lift is a sole that leaves the floor for MIN_OFF or longer, rises LIFT_M or more and lands again within the plan. It is
  a step when it lands STEP_M or more away, and it is fresh when it begins during the plan, not before it. flight is the
  longest stretch (s) with no contact loaded."""
  global _robot
  if _robot is None:
    _robot = Robot()
  r = _robot
  t = d["t"].to_numpy()
  dt = float(t[1] - t[0])
  nj = r.nj
  X = d[[f"x{i}" for i in range(12 + nj)]].to_numpy()
  W = d[[f"u{i}" for i in range(18)]].to_numpy().reshape(len(d), 3, 6)
  force = np.linalg.norm(W[:, :, :3], axis=-1)
  loaded = force > LOAD
  floor_z = float(d["floor"].iloc[0])
  soles = np.zeros((len(d), 2, 3))
  low = np.zeros((len(d), 2))
  for k in range(len(d)):
    places, _ = r.place(X[k])
    soles[k, 0], soles[k, 1] = places[0][0], places[1][0]
    b = r.point_bottoms()
    low[k] = [b[0].min() - floor_z, b[1].min() - floor_z]
  lifts, steps, fresh_lifts, fresh_steps, first_lift, max_step, max_lift = 0, 0, 0, 0, np.nan, 0.0, 0.0
  feet = ""
  for s in (0, 1):
    for a, b in runs(~loaded[:, s]):
      if b >= len(d) or (b - a) * dt < MIN_OFF - 1e-9:
        continue                                    # does not land again within the plan, or too short
      h = float(low[a:b, s].max())
      if h < LIFT_M:
        continue
      fresh = a > 0                                 # the sole lifts off during the plan; it was not in the air at the start
      before = soles[a - 1, s] if a > 0 else soles[0, s]
      dist = float(np.linalg.norm((soles[b, s] - before)[:2]))
      lifts += 1
      fresh_lifts += int(fresh)
      max_lift = max(max_lift, h)
      max_step = max(max_step, dist)
      if fresh:
        first_lift = min(first_lift, a * dt) if np.isfinite(first_lift) else a * dt
      if dist >= STEP_M:
        steps += 1
        fresh_steps += int(fresh)
        feet += "LR"[s]
  none = ~loaded.any(1)
  flight = max([(b - a) * dt for a, b in runs(none)], default=0.0)
  sel = np.arange(0, len(d), EVERY)
  return dict(lifts=lifts, steps=steps, fresh_lifts=fresh_lifts, fresh_steps=fresh_steps, step_feet=feet, max_step=max_step, max_lift=max_lift, first_lift=first_lift, flight=flight,
              q=X[sel, 12:12 + nj].astype(np.float32), pelvis=X[sel, 8:12].astype(np.float32), soles=soles[sel].astype(np.float32),
              loaded=loaded[sel])


def job(group):
  """Read the plans of one archive. Returns [(index, result, or None for a missing plan)]."""
  arch, members = group
  out = []
  with tarfile.open(arch, "r:gz") as tf:
    names = set(tf.getnames())
    for i, member in members:
      name = member if member in names else "./" + member
      if name not in names:
        out.append((i, None))
        continue
      out.append((i, analyse(pd.read_csv(io.BytesIO(tf.extractfile(name).read())))))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("run", help="the folder of the labelling run")
  ap.add_argument("plans", help="the folder with the run's plan archives, e<episode>.tar.gz")
  ap.add_argument("out", help="the hints to write (.npz)")
  ap.add_argument("--workers", type=int, default=4, help="processes that read archives at the same time")
  a = ap.parse_args()
  lab = pd.read_csv(os.path.join(a.run, "labels.csv"), keep_default_na=False)
  lab = lab[lab["safe"].astype(str) == "True"].reset_index(drop=True)
  items, x58 = [], []
  for e, g in lab.groupby("episode", sort=True):
    meta = pd.read_csv(os.path.join(a.run, f"e{e}", "meta.csv"), keep_default_na=False)
    meta = meta.set_index(["robot", "snapshot"])
    starts = {}
    for i, l in g.iterrows():
      m = meta.loc[(int(l["robot"]), int(l["snapshot"]))]
      frame, row = int(float(m["frame"])), int(m["row"])
      assert m["file"] == f"starts_{frame}.csv", f"e{e}: {m['file']} is not the frame's start file"
      if frame not in starts:
        starts[frame] = np.loadtxt(os.path.join(a.run, f"e{e}", f"starts_{frame}.csv"), delimiter=",", skiprows=1, ndmin=2)
      x58.append((i, starts[frame][row]))
      plan = f"plan_{row}" + ("_t2" if int(float(l["best_try"])) == 2 else "") + ".csv"
      items.append((i, os.path.join(a.plans, f"e{e}.tar.gz"), f"{frame}/{plan}"))
  x58 = dict(x58)
  groups = {}
  for i, arch, member in items:
    groups.setdefault(arch, []).append((i, member))
  print(f"{len(items)} safe states in {len(groups)} archives; reading their plans with {a.workers} workers", flush=True)
  got = {}
  with Pool(a.workers) as pool:
    for n, res in enumerate(pool.imap_unordered(job, list(groups.items()))):
      got.update(dict(res))
      if (n + 1) % 50 == 0:
        print(f"  {n + 1} of {len(groups)} archives, {len(got)} plans", flush=True)
  idx = np.array([i for i, _, _ in items if got.get(i) is not None])
  missing = len(items) - len(idx)
  rows = [got[i] for i in idx]
  first = np.abs(np.stack([r["q"][0] for r in rows]) - np.stack([x58[i][12:35] for i in idx])).max()
  print(f"the plans' first joint angles against the start files': largest difference {first:.2e} rad", flush=True)
  out = dict(index=idx, joints=np.array(Robot().joints), x58=np.stack([x58[i] for i in idx]).astype(np.float64),
             every=np.array([EVERY]), load_n=np.array([LOAD]), min_off_s=np.array([MIN_OFF]), lift_m=np.array([LIFT_M]), step_m=np.array([STEP_M]))
  # labels.csv is read as text (keep_default_na=False), and some whole numbers are written as "45.0"
  for k in ("episode", "robot", "snapshot", "frame", "best_try"):
    v = pd.to_numeric(lab[k]).to_numpy()[idx].astype(np.float64)
    assert np.all(v == np.round(v)), f"{k} is not a whole number"
    out[k] = v.astype(np.int64)
  for k in ("run_s", "pelvis_z", "flight_s"):
    out[k] = pd.to_numeric(lab[k]).to_numpy()[idx].astype(np.float64)
  out["clip"] = lab["clip"].to_numpy()[idx].astype(str)
  for k in ("lifts", "steps", "fresh_lifts", "fresh_steps", "max_step", "max_lift", "first_lift", "flight"):
    out[k] = np.array([r[k] for r in rows])
  out["step_feet"] = np.array([r["step_feet"] for r in rows])
  for k in ("q", "pelvis", "soles", "loaded"):
    out[k] = np.stack([r[k] for r in rows])
  np.savez_compressed(a.out, **out)
  leap = out["flight"] > 0.3
  tip = np.char.startswith(out["clip"], "tip_")
  print(f"{len(idx)} safe plans read ({missing} missing); tips {int(tip.sum())}, hard states {int((~tip).sum())}; "
        f"leaps (nothing on the floor for more than 0.3 s): {int(leap.sum())}")
  for tag, m in (("tips", tip), ("hard states", ~tip)):
    k = m & ~leap
    print(f"  {tag}, leaps left out: {int(k.sum())}; a fresh step (a sole on the floor lifts and lands {STEP_M * 100:.0f} cm or more away): "
          f"{int((k & (out['fresh_steps'] > 0)).sum())}; more than one step {int((k & (out['fresh_steps'] > 1)).sum())}")
  print(f"saved {a.out}")


if __name__ == "__main__":
  main()
