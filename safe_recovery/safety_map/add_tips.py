"""Add labelled tipping states to a label set, so the safety map also trains on a standing robot that tips over.

    python -m safe_recovery.safety_map.add_tips labels.npz tip_labels.npz tips_meta.csv out.npz

labels.npz      labels of the collected states (label.py lookahead, then cbvf_targets.py)
tip_labels.npz  the same for the training tips, labelled with --all
tips_meta.csv   the direction and angle of each tip, row for row (planner/python/tip_starts_training.py)

The tips join as a clip and a source of their own, "tips_train". An episode is one direction and a 10 degree band of
angle, so train.py's split holds out whole groups of neighbouring tips, not single tips next to trained ones. The lean
of a tip is its angle.
"""
import sys

import numpy as np

KEYS = ("f", "h", "kind", "episode", "clip", "snapshot", "source", "z", "lean", "held_start", "fall", "t_touch", "clear", "held",
        "end_stance", "speed_end", "landings", "state", "driver")


def main(labels, tip_labels, meta, out):
  d, t = np.load(labels), np.load(tip_labels)
  m = np.loadtxt(meta, delimiter=",", skiprows=1, ndmin=2)
  n = len(t["h"])
  assert len(m) == n, f"{len(m)} rows of meta for {n} tip labels"
  assert (t["tip"] == m[:, 2].astype(int)).all(), "the rows of the meta file are not in the order of the tip labels"
  names = [str(s) for s in d["source_names"]] + ["tips_train"]
  psi, angle = m[:, 0], m[:, 1]
  tip = dict(t)
  tip["source"] = np.full(n, len(names) - 1, dtype=d["source"].dtype)
  tip["clip"] = np.full(n, "tips_train")
  tip["episode"] = (9_000_000 + np.round(psi).astype(np.int64) * 100 + (angle // 10).astype(np.int64)).astype(d["episode"].dtype)
  tip["lean"] = angle.astype(d["lean"].dtype)
  tip["fall"] = np.zeros(n, bool)
  tip["held_start"] = np.zeros(n, bool)
  keys = KEYS + (("lag",) if "lag" in d and "lag" in t else ())       # the loop delay, when both files have it
  outd = {k: np.concatenate([d[k], tip[k].astype(d[k].dtype) if d[k].dtype.kind != "U" else tip[k]]) for k in keys}
  outd["source_names"] = np.array(names)
  outd["lookahead"] = d["lookahead"]
  outd["tip_psi"] = np.concatenate([np.full(len(d["h"]), np.nan), psi])
  outd["tip_angle"] = np.concatenate([np.full(len(d["h"]), np.nan), angle])
  np.savez_compressed(out, **outd)
  caught = t["h"] <= 0
  print(f"{len(d['h'])} states + {n} training tips = {len(outd['h'])}; tips caught {caught.mean():.3f}; "
        f"forward (psi 0) caught up to {angle[(psi == 0) & caught].max() if ((psi == 0) & caught).any() else float('nan'):.0f} deg; saved {out}")


if __name__ == "__main__":
  main(*sys.argv[1:5])
