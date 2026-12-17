"""Does the tracker slow down as it nears the safety boundary? Reads saved traces and runs no simulation.

    python -m safe_recovery.evaluation.boundary_approach <label>=<folder> [<label>=<folder> ...]

Each folder holds the files that scripts/evaluate.sh writes with evaluation/hard_commands.py for one controller:
hard_d<delay in ms>_r<run>.npz, for delays of 0 and 30 ms and runs 0 to 2. The controller must be a switch with a
separate tracker (a `switch:` spec), so that the steps of the tracker alone can be told apart.

It counts only steps of the squat, lunge and jump commands where the tracker acts alone: w = 0 at this step and the
next, and no forbidden contact. Per band of h it prints how fast h rises (median and 95th percentile over the rising
steps, per second) and the share of steps that break the barrier's decay rule h_next <= G * h. With G = exp(-1.5 * 0.02)
= 0.970446, a decay rate of 1.5 per second at 20 ms steps, h may move toward the boundary by at most 3% of its margin in
one step.
"""
import os
import sys

import numpy as np

G = 0.970446
DT = 0.02
BANDS = [(-0.14, -0.10), (-0.10, -0.08), (-0.08, -0.06), (-0.06, -0.045), (-0.045, -0.03)]


def traces(folder, ms):
  """h at a step, h at the next one, and which steps count, over all runs at this delay; None without files."""
  H, H1, OK = [], [], []
  for r in (0, 1, 2):
    p = os.path.join(folder, f"hard_d{ms}_r{r}.npz")
    if not os.path.exists(p):
      continue
    d = np.load(p)
    name = str(d["ctrls"][0])
    sel = np.isin(d["kinds"], ["squat", "lunge", "jump"])
    h, w, touched = d[f"{name}__tr_h"][sel], d[f"{name}__tr_w"][sel], d[f"{name}__tr_touched"][sel]
    H.append(h[:, :-1])
    H1.append(h[:, 1:])
    OK.append((w[:, :-1] == 0) & (w[:, 1:] == 0) & ~touched[:, :-1] & ~touched[:, 1:])
  return [np.concatenate(x) for x in (H, H1, OK)] if H else None


def main(rows):
  for ms in (0, 30):
    print(f"== {ms} ms: squat, lunge and jump commands, the tracker alone ==")
    for label, folder in rows:
      got = traces(folder, ms)
      if got is None:
        print(f"  {label:36s} (no files)")
        continue
      h0, h1, ok = got
      rate = (h1 - h0) / DT
      broken = h1 > G * h0
      above = ok & (h0 >= -0.14) & (h0 < -0.03)
      print(f"  {label:36s} all tracker-only steps with h in [-0.14, -0.03): {int(above.sum())}, breaks the decay "
            f"rule {100 * (above & broken).sum() / max(above.sum(), 1):.1f}%, median rise on rising steps "
            f"{np.median(rate[above & (rate > 0)]):.3f}/s")
      near = ok & (h0 >= -0.10) & (h0 < -0.03)
      print(f"  {label:36s} steps with h in [-0.10, -0.03): {100 * near.sum() / ok.sum():.1f}% of tracker-only steps; "
            f"breaks the decay rule there {100 * (near & broken).sum() / max(near.sum(), 1):.1f}%")
      for lo, hi in BANDS:
        m = ok & (h0 >= lo) & (h0 < hi)
        up = m & (rate > 0)
        print(f"      [{lo:+.3f},{hi:+.3f}) n {int(m.sum()):6d}: rise {np.median(rate[up]) if up.any() else float('nan'):.3f}/s, "
              f"p95 {np.percentile(rate[up], 95) if up.any() else float('nan'):.2f}/s, breaks rule "
              f"{100 * (m & broken).sum() / max(m.sum(), 1):4.1f}%")
    print()


if __name__ == "__main__":
  if len(sys.argv) < 2 or any("=" not in a for a in sys.argv[1:]):
    raise SystemExit(__doc__)
  main([a.split("=", 1) for a in sys.argv[1:]])
