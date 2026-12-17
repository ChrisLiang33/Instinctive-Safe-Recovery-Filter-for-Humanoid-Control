"""Check one or more safety maps on the held-out states of a label set.

    python -m safe_recovery.safety_map.check labels.npz tip_labels.npz name=map.pt [name2=map2.pt ...]

labels.npz is the set the maps were trained on; the held-out part is train.py's split with seed 0. tip_labels.npz holds
labelled forward tips that are not in the training set. Printed per map:
  held out      agreement with the labels; called safe though not caught (the dangerous error); called unsafe though
                caught (a false alarm)
  held stance   states recorded while the robot held the three-point stance: the map's h and the share called unsafe
  ordinary      states from ordinary clips (not the fallAndGetUp ones) that the backup policy catches, low or bent
                (pelvis below 0.6 m, or torso leaning more than 30 degrees) and upright: the share called unsafe
  tips held out the training tips of add_tips.py that the split held out, when labels.npz has them; all the other
                numbers leave the training tips out
  loop delay    the errors for each loop delay, when the labels have one
  size          on held-out states not caught, how the map's h follows the label's (correlation of asinh(h / 0.1))
  tips          for each forward tip of tip_labels.npz, the label and the map's h

Ordinary motion means the sources (label.py collect --source) named base or base_low, or whose name starts with
tracker.
"""
import sys

import numpy as np
import torch

from safe_recovery.safety_map.train import split


def main(labels, tip_labels, *maps):
  d = np.load(labels)
  t = np.load(tip_labels)
  f, h = d["f"], d["h"]
  val, _ = split(d["episode"], d["clip"], 0)
  names = [str(s) for s in d["source_names"]]
  src = np.array([names[s] for s in d["source"]])
  safe = h <= 0
  tipsrc = src == "tips_train"                        # the training tips (add_tips.py), reported apart
  val_all = val
  val = val & ~tipsrc
  ordinary = ~d["fall"] & (np.isin(src, ["base", "base_low"]) | np.char.startswith(src.astype(str), "tracker"))
  low = (d["z"] < 0.6) | (d["lean"] > 30.0)
  sets = {
    "held stance": val & d["held_start"],
    "ordinary low or bent, caught": val & ordinary & low & safe,
    "  of which pelvis below 0.6 m": val & ordinary & (d["z"] < 0.6) & safe,
    "  of which leaning over 30 deg": val & ordinary & (d["lean"] > 30.0) & (d["z"] >= 0.6) & safe,
    "ordinary upright, caught": val & ordinary & ~low & safe,
  }
  print(f"{int(val.sum())} held-out states of {len(h)}; caught {safe[val].mean():.3f}")
  print(f"ordinary low or bent held out: {int((val & ordinary & low).sum())}, caught {safe[val & ordinary & low].mean():.3f}; "
        f"held stance held out: {int(sets['held stance'].sum())}, caught {safe[sets['held stance']].mean():.3f}")
  tip_order = np.argsort(t["tip"])
  for spec in maps:
    name, path = spec.split("=", 1)
    m = torch.jit.load(path).eval()
    with torch.no_grad():
      hm = m(torch.as_tensor(f, dtype=torch.float32)).numpy()
      ht = m(torch.as_tensor(t["f"], dtype=torch.float32)).numpy()
    print(f"\n{name} ({path})")
    v = val
    print(f"  held out: agree {((hm[v] <= 0) == safe[v]).mean():.3f}; called safe though not caught {(hm[v & ~safe] <= 0).mean():.3f}; "
          f"called unsafe though caught {(hm[v & safe] > 0).mean():.3f}")
    for k, s in sets.items():
      if not s.any():
        print(f"  {k:34s} none")
        continue
      q = np.percentile(hm[s], [5, 50, 95])
      print(f"  {k:34s} {int(s.sum()):6d} states: map h median {q[1]:+.3f} (5% {q[0]:+.3f}, 95% {q[2]:+.3f}); called unsafe {(hm[s] > 0).mean():.3f}")
    if tipsrc.any():
      vt = val_all & tipsrc
      fw = vt & (np.abs(d["tip_psi"]) < 1e-6)
      print(f"  held-out training tips ({int(vt.sum())}, whole direction and angle groups): agree {((hm[vt] <= 0) == safe[vt]).mean():.3f}; "
            f"called safe though not caught {(hm[vt & ~safe] <= 0).mean():.3f}; called unsafe though caught {(hm[vt & safe] > 0).mean():.3f}"
            + (f"; forward ones {int(fw.sum())}" if fw.any() else "; none forward"))
    if "lag" in d:
      lag = d["lag"]
      sq = sets["ordinary low or bent, caught"]
      print("  by loop delay, held out: " + "; ".join(
        f"{ms:.0f} ms caught {safe[v & (lag == ms)].mean():.3f}, missed {(hm[v & ~safe & (lag == ms)] <= 0).mean():.3f}, "
        f"low or bent false alarms {(hm[sq & (lag == ms)] > 0).mean():.3f}" for ms in np.unique(lag)))
    u = v & ~safe
    za, zb = np.arcsinh(h[u] / 0.1), np.arcsinh(hm[u] / 0.1)
    print(f"  size, held out, not caught: correlation {np.corrcoef(za, zb)[0, 1]:.3f}; label median {np.median(h[u]):.3f}, map median {np.median(hm[u]):.3f}")
    print("  tips:")
    for i in tip_order:
      lab = "caught" if t["held"][i] else (f"touch after {t['t_touch'][i]:.2f} s" if np.isfinite(t["t_touch"][i]) else "not held, no touch")
      print(f"    {int(t['tip'][i]):3d} deg: label h {t['h'][i]:+.3f} ({lab}); map h {ht[i]:+.3f} ({'safe' if ht[i] <= 0 else 'unsafe'})")


if __name__ == "__main__":
  main(*sys.argv[1:])
