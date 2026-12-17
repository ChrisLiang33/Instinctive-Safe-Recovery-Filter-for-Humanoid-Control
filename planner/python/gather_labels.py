"""Join the planner's results and the scorer's numbers into the labels of one episode.

    python planner/python/gather_labels.py <episode dir> <work dir>

<work dir>/<frame>/ holds what the planner left for the states of that root frame: solve.out, with a RESULT line per
try, and scores.csv, score.py's table of the plans (plan_<row>.csv for the first try, plan_<row>_t2.csv for the
second). planner/scripts/label_states.sh makes both and then calls this script.

It writes <episode dir>/labels.csv, one row per state of meta.csv, in time. A solved state gets the numbers of each try
and the label. A try is clean when its penalty is 0, it stays inside its root frame, and the pelvis
stays within 2 cm of the plan when its controls are replayed exactly. The state is safe when a try is clean. Its penalty
(column fine) is that of the clean try, or else the lowest penalty among the tries that stayed inside their frame.

A state that starts on the floor is not solved. It is unsafe, its penalty is FLOOR_FINE, and on_floor marks it.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

KEEP = ("fine", "torque_peak", "wrist_peak", "speed_peak", "clear_peak", "hand_n_peak", "hop_s", "flight_s", "pelvis_rise", "up_speed_peak", "dc_peak", "dc_over",
        "start_overlap_peak", "pelvis_tilt_peak")
PARTS = ("joints", "speed", "torque", "wrist", "floor", "travel", "clear")
FLOOR_FINE = 10.0     # the penalty of a state that starts on the floor; solved unsafe states mostly lie between 0.01 and 100


def tries_of(folder):
  """{(row, try): numbers} of the plans of one root frame. Returns an empty dict when that frame was not solved."""
  out = {}
  path = os.path.join(folder, "solve.out")
  if not os.path.exists(path):
    return out
  for line in open(path, errors="ignore"):
    if line.startswith("RESULT"):
      r = dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)
      out[(int(r["row"]), int(r.get("try", 1)))] = dict(replay_cm=100 * float(r["replay_far"]), rounds=int(float(r["iters"])), minutes=float(r["wall_s"]) / 60, good=int(r.get("good", 0)))
  path = os.path.join(folder, "scores.csv")
  if os.path.exists(path):
    for s in pd.read_csv(path).itertuples():
      m = re.fullmatch(r"plan_(\d+)(_t2)?\.csv", s.plan)
      key = (int(m.group(1)), 2 if m.group(2) else 1)
      if key in out:
        d = s._asdict()
        out[key].update({k: float(d[k]) for k in KEEP if k in d})
        out[key].update(valid=bool(d["valid"]), stance=float(d["stance"]),
                        broken=" ".join(f"{k}:{d[k]:.2g}" for k in PARTS if d[k] > 0) + (f" stance:{d['stance']:.2g}" if d["stance"] > 0 else ""))
  return out


def main(episode, work):
  meta = pd.read_csv(os.path.join(episode, "meta.csv"), keep_default_na=False)
  runs = {}
  rows = []
  for m in meta.itertuples():
    row = dict(episode=m.episode, clip=m.clip, robot=m.robot, snapshot=m.snapshot, clip_s=m.clip_s, run_s=m.run_s, lost_for_s=m.lost_for_s, pelvis_z=m.pelvis_z,
               pitch_deg=m.pitch_deg, com_speed=m.com_speed, frame=m.frame, solved=int(m.solve), on_floor_cm=m.on_floor_cm, start_overlap_cm=m.start_overlap_cm,
               safe=False, fine=np.nan, tries=0, on_floor=bool(int(m.solve) == 0 and str(m.on_floor_row) != ""))
    if row["on_floor"]:
      row["fine"] = FLOOR_FINE
    if int(m.solve) == 1:
      frame = int(float(m.frame))
      if frame not in runs:
        runs[frame] = tries_of(os.path.join(work, str(frame)))
      got = [(t, runs[frame][(int(m.row), t)]) for t in (1, 2) if (int(m.row), t) in runs[frame] and "fine" in runs[frame][(int(m.row), t)]]
      row["tries"] = len(got)
      for t, g in got:
        clean = bool(g["fine"] <= 1e-9 and g["valid"] and g["replay_cm"] <= 2.0)
        row.update({f"fine{t}": g["fine"], f"clean{t}": clean, f"replay{t}_cm": g["replay_cm"], f"minutes{t}": g["minutes"], f"rounds{t}": g["rounds"], f"broken{t}": g["broken"]})
      if got:
        inside = [(t, g) for t, g in got if g["valid"]] or got
        t, best = min(inside, key=lambda tg: (not (tg[1]["fine"] <= 1e-9 and tg[1]["valid"] and tg[1]["replay_cm"] <= 2.0), tg[1]["fine"]))
        row.update(safe=bool(best["fine"] <= 1e-9 and best["valid"] and best["replay_cm"] <= 2.0), fine=best["fine"], best_try=t, valid=best["valid"], replay_cm=best["replay_cm"],
                   **{k: best[k] for k in KEEP if k in best and k != "fine"})
    rows.append(row)
  t = pd.DataFrame(rows)
  t.to_csv(os.path.join(episode, "labels.csv"), index=False)
  solved = t[t["solved"] == 1]
  print(f"{os.path.basename(os.path.normpath(episode))}: {len(t)} states, {len(solved)} solved, {int(t['safe'].sum())} safe, {int((solved['tries'] == 0).sum())} without a result")


if __name__ == "__main__":
  main(*sys.argv[1:3])
