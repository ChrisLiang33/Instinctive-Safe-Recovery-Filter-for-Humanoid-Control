"""Pick the h at which the switch starts to blend toward the backup policy, for a new safety map.

    python -m safe_recovery.safety_map.pick_band labels.npz ref_map.pt ref_start map.pt

The last printed line is "LO <value>".

Maps trained on different labels have different scales below zero, so the same start would hand over more or less often.
The start of the new map is chosen to match a reference map: both begin to blend on the same share of ordinary states.
The states are the held-out ones of labels.npz from ordinary clips (as in check.py) that the backup policy catches. If
the reference map reads h > ref_start on a share r of them, the new start is the (1 - r) quantile of the new map's h on
the same states, and at most -0.002.
"""
import sys

import numpy as np
import torch

from safe_recovery.safety_map.train import split


def main(labels, ref, ref_lo, new):
  d = np.load(labels)
  val, _ = split(d["episode"], d["clip"], 0)
  names = [str(s) for s in d["source_names"]]
  src = np.array([names[s] for s in d["source"]])
  ordinary = ~d["fall"] & (np.isin(src, ["base", "base_low"]) | np.char.startswith(src.astype(str), "tracker"))
  sel = val & ordinary & (d["h"] <= 0)
  f = torch.as_tensor(d["f"][sel], dtype=torch.float32)
  with torch.no_grad():
    hr = torch.jit.load(ref).eval()(f).numpy()
    hn = torch.jit.load(new).eval()(f).numpy()
  r = float((hr > float(ref_lo)).mean())
  lo = min(float(np.quantile(hn, 1.0 - r)), -0.002)
  print(f"{int(sel.sum())} held-out ordinary caught states; the reference map blends on {100 * r:.1f}% of them (h > {float(ref_lo):+.3f}), "
        f"calls {100 * (hr > 0).mean():.1f}% unsafe; the new map: h median {np.median(hn):+.4f}, calls {100 * (hn > 0).mean():.1f}% unsafe, "
        f"blends on {100 * (hn > lo).mean():.1f}% from its start {lo:+.4f}")
  print(f"LO {lo:.4f}")


if __name__ == "__main__":
  main(*sys.argv[1:])
