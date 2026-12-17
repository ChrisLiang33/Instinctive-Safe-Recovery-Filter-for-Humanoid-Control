"""Pool the simulation tests of one or more controllers into one table.

    python -m safe_recovery.evaluation.summarize student=results/student teacher=results/teacher

Each folder is what scripts/evaluate.sh writes for one controller:
  clips_d<ms>_s<seed>.log    evaluation/clips.py, the clip table at a loop delay of <ms>
  push_<set>_d<ms>.npz       evaluation/pushes.py, 250 N mid-stride pushes
  hard_d<ms>_r<run>.npz      evaluation/hard_commands.py, squats, lunges, jumps and commanded falls
  stress_s<seed>.log         evaluation/clips.py --dr, the clip table under full randomization
Every number pools all robots of all runs, with each run's own number after it. A catch is a run without a forbidden floor
contact. A false hand-over is an ordinary upright clip on which the latch turned on after the first second.
"""
import glob
import os
import re
import sys

import numpy as np

ROW = re.compile(r"^(\S+)\s+(other|falls|all)\s+(upright|pre-fall|on floor)\s+(\d+)\s+(.*)$")
DIRECTIONS = ("forward", "back", "left", "right")


def sections(path):
  """{section: {(clips, start): (robots, [numbers])}} for the tested controller (the one after "before") in a clips.py log."""
  out, part = {}, None
  for line in open(path):
    line = line.rstrip("\n")
    if line.startswith("controller clips  start"):
      part = "run" if "no forbidden touch" in line else "hold" if "latched" in line else "switch" if "w > 0" in line else None
      continue
    m = ROW.match(line)
    if part and m and m.group(1) != "before":
      vals = [float(x.rstrip("%")) if x != "-" else np.nan for x in m.group(5).split()]
      out.setdefault(part, {})[(m.group(2), m.group(3))] = (int(m.group(4)), vals)
  return out


def pooled(parts):
  """[(robots, percent)] -> "pooled% of robots (run / run / run)"."""
  n = sum(p[0] for p in parts)
  if n == 0:
    return "-"
  v = sum(p[0] * p[1] for p in parts) / n
  return f"{v:5.1f}% of {n:4d} ({' / '.join(f'{p[1]:.0f}' for p in parts)})"


def clip_table(title, folders, pattern):
  rows = []
  for name, folder in folders:
    logs = [sections(p) for p in sorted(glob.glob(os.path.join(folder, pattern)))]
    if not logs:
      continue
    cell = lambda part, key, col: pooled([(s[part][key][0], s[part][key][1][col]) for s in logs if key in s.get(part, {})])  # noqa: E731
    rows.append(f"  {name:16s} falls {cell('run', ('falls', 'upright'), 0)}   pre-fall starts {cell('run', ('falls', 'pre-fall'), 0)}   "
                f"ordinary {cell('run', ('other', 'upright'), 0)}   false hand-over {cell('hold', ('other', 'upright'), 1)}")
  if rows:
    print(title, *rows, "", sep="\n")


def saved(path):
  """The arrays of a pushes.py or hard_commands.py file, and the name its controller was saved under."""
  d = np.load(path)
  names = [k[:-len("__k_touch")] for k in d.files if k.endswith("__k_touch")]
  assert len(names) == 1, f"{path} holds {len(names)} controllers; summarize.py reads one per file"
  return d, names[0]


def push_table(folders):
  for ms in (0, 20, 30):
    rows = []
    for name, folder in folders:
      parts, caught, total = [], np.zeros(4), np.zeros(4)
      for path in (os.path.join(folder, f"push_{s}_d{ms}.npz") for s in ("strict", "broad", "fresh3", "fresh4")):
        if not os.path.exists(path):
          continue
        d, key = saved(path)
        pushed, ok = d["forces"] > 0, d[f"{key}__k_touch"] < 0
        parts.append((int(pushed.sum()), 100 * ok[pushed].mean()))
        for i in range(4):
          caught[i] += ok[pushed & (d["dirs"] == i)].sum()
          total[i] += (pushed & (d["dirs"] == i)).sum()
      if parts:
        rows.append(f"  {name:16s} all {pooled(parts)}   " + "  ".join(f"{n} {100 * caught[i] / max(total[i], 1):.0f}" for i, n in enumerate(DIRECTIONS)))
    if rows:
      print(f"250 N mid-stride pushes caught, {ms} ms loop delay (per start set: strict, broad, two fresh draws)", *rows, "", sep="\n")


def hard_table(folders):
  for ms in (0, 30):
    for kind in ("squat", "lunge", "jump", "fall"):
      rows = []
      for name, folder in folders:
        files = [saved(p) for p in sorted(glob.glob(os.path.join(folder, f"hard_d{ms}_r*.npz")))]
        if not files:
          continue
        pick = lambda k: [d[f"{key}__{k}"][d["kinds"] == kind] for d, key in files]  # noqa: E731
        share = lambda xs: pooled([(len(x), 100 * x.mean()) for x in xs])  # noqa: E731
        line = f"  {name:16s} caught {share([x < 0 for x in pick('k_touch')])}   handed over {share([x >= 0 for x in pick('k_latch')])}"
        if kind in ("squat", "lunge"):
          depth = [np.clip((z0 - zr) / np.maximum(z0 - zc, 0.05), 0.0, 1.5) for z0, zr, zc in zip(pick("z0"), pick("zr_min"), pick("zc_min"))]
          line += f"   share of the commanded depth {np.median(np.concatenate(depth)):.2f}"
        rows.append(line)
      if rows:
        print(f"hard commands: {kind}, {ms} ms loop delay", *rows, "", sep="\n")


def main():
  if len(sys.argv) < 2 or any("=" not in a for a in sys.argv[1:]):
    raise SystemExit(__doc__)
  folders = [tuple(a.split("=", 1)) for a in sys.argv[1:]]
  for ms in (0, 30):
    clip_table(f"clips caught, {ms} ms loop delay", folders, f"clips_d{ms}_s*.log")
  push_table(folders)
  hard_table(folders)
  clip_table("stress test: clips under full randomization", folders, "stress_s*.log")


if __name__ == "__main__":
  main()
