"""Join the labels of a run's episodes into one table and print a summary.

    python planner/python/gather_run.py <run dir> [threads=4]

Reads <run dir>/e*/labels.csv (gather_labels.py) and writes <run dir>/labels.csv, one row per state. It prints, per
clip, how many states there are, how many were solved, how many are safe, and the cost. threads is the number of threads
per solve, which turns wall time into CPU time.
"""
import glob
import os
import re
import sys

import pandas as pd


def main(run, threads=4):
  threads = int(threads)
  files = sorted(glob.glob(os.path.join(run, "e*", "labels.csv")), key=lambda p: int(re.search(r"e(\d+)", os.path.basename(os.path.dirname(p))).group(1)))
  metas = glob.glob(os.path.join(run, "e*", "meta.csv"))
  if not files:
    raise SystemExit(f"no labels yet ({len(metas)} episodes without labels)")
  t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
  t.to_csv(os.path.join(run, "labels.csv"), index=False)
  for c in ("minutes1", "minutes2", "fine1", "fine2", "clean1", "clean2"):
    if c not in t.columns:
      t[c] = float("nan")
  t["cpu_min"] = threads * (t["minutes1"].fillna(0) + t["minutes2"].fillna(0))
  solved = t[t["solved"] == 1]
  g = t.groupby("clip", sort=False)
  out = pd.DataFrame(dict(states=g.size(), on_floor=g.apply(lambda x: int((x["solved"] == 0).sum())), solved=g["solved"].sum(), safe=g["safe"].sum(),
                          safe_first_try=g.apply(lambda x: int((x["clean1"] == True).sum())),  # noqa: E712
                          second_tries=g.apply(lambda x: int(x["minutes2"].notna().sum())), no_result=g.apply(lambda x: int(((x["solved"] == 1) & (x["tries"] == 0)).sum())),
                          cpu_min_per_solved=g.apply(lambda x: round(x.loc[x["solved"] == 1, "cpu_min"].mean(), 1))))
  out["safe_share_of_solved"] = (out["safe"] / out["solved"]).round(3)
  pd.set_option("display.width", 250)
  print(f"{len(files)} of {len(metas)} episodes gathered")
  print(out.to_string())
  print(f"\nall: {len(t)} states; {len(solved)} solved, {int((t['solved'] == 0).sum())} not solved (on the floor, or no root frame); safe {int(t['safe'].sum())} ({t['safe'].sum() / max(len(solved), 1):.1%} of the solved), "
        f"{int((solved['clean1'] == True).sum())} of them on the first try; second tries {int(solved['minutes2'].notna().sum())}; without a result {int((solved['tries'] == 0).sum())}")  # noqa: E712
  print(f"cost: first tries {threads * solved['minutes1'].mean():.1f} CPU-minutes each (median {threads * solved['minutes1'].median():.1f}); all tries {solved['cpu_min'].sum() / 60:.0f} CPU-hours, "
        f"{solved['cpu_min'].mean():.1f} CPU-minutes a solved state")
  safe = t[t["safe"]]
  if len(safe):
    cols = [c for c in ("flight_s", "pelvis_rise", "up_speed_peak", "dc_peak", "hand_n_peak", "torque_peak", "wrist_peak", "speed_peak", "replay_cm") if c in safe.columns]
    print("safe plans:", ", ".join(f"{c} median {safe[c].median():.2f} max {safe[c].max():.2f}" for c in cols))
    if "pelvis_rise" in safe.columns:
      print(f"safe plans that leave the floor for more than 0.3 s: {int((safe['flight_s'] > 0.3).sum())}; that lift the pelvis more than 20 cm above its start: {int((safe['pelvis_rise'] > 0.2).sum())}; "
            f"outside a real motor's torque-speed line: {int((safe['dc_peak'] > 1.0).sum())}")


if __name__ == "__main__":
  main(*sys.argv[1:3])
