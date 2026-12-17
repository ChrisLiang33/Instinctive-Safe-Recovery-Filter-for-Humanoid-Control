"""Turn the labels of a look-ahead run into training targets with a control barrier-value function (CBVF) safe side.

    python -m safe_recovery.safety_map.cbvf_targets labels.npz out_prefix

labels.npz is written by `label.py lookahead --cbvf <gammas>`. For every target the script writes
<out_prefix>_<tag>.npz, the same file with h replaced:
  plain         the plain labels: h = -(the smallest forbidden clearance of the run, uncapped) for a caught state
  cbvf<g>       h = -B, where B is the minimum over the run of e^(gamma tau) min(clearance, cap)
  cbvf_body<g>  the same with the body clearance, which leaves out the ankle linkage braces and has its own cap. The
                braces sit 3 to 4 cm above the floor on a planted foot, so they hold the plain clearance near 3 cm in
                every normal stance.
<g> is gamma without its decimal point. The released map uses cbvf_body15: the body clearance, gamma 1.5 per second and a cap
of 20 cm.

B is the backup policy's own control barrier-value (Choi et al., CDC 2021); the sign is flipped so that h <= 0 is safe.
Its zero level set is that of the plain labels, so the same states count as caught and only the shape of the safe side
changes.
Unsafe states keep the plain label, 0.1 / (time to the forbidden contact): the clearance at the first contact is about
0 for all of them, so the CBVF would not tell them apart.
"""
import sys

import numpy as np


def main(path, prefix):
  d = np.load(path)
  base = {k: d[k] for k in d.files}
  held, h = d["held"], d["h"]
  gam = sorted(k for k in d.files if k.startswith("cbvf_") and not k.endswith("_cap"))
  assert gam, f"{path} has no cbvf_<gamma> arrays (run label.py lookahead with --cbvf)"
  outs = {"plain": h}
  for k in gam:
    body = k.startswith("cbvf_body_")                 # cbvf_body<g>: without the ankle linkage braces
    g = float(k[len("cbvf_body_" if body else "cbvf_"):])
    B = d[k].astype(np.float64)
    assert (B[held] > 0).all(), f"{k}: a caught state with B <= 0"
    outs[f"{'cbvf_body' if body else 'cbvf'}{g:g}".replace(".", "")] = np.where(held, -B, h)
  cap = float(d["cbvf_cap"][0])
  bcap = float(d["cbvf_body_cap"][0]) if "cbvf_body_cap" in d.files else cap
  for tag, hn in outs.items():
    o = dict(base)
    o["h"] = hn
    o["kind"] = np.where(hn <= 0, "safe", "unsafe")
    np.savez_compressed(f"{prefix}_{tag}.npz", **o)
    hc = hn[held]
    q = np.percentile(hc, [5, 25, 50, 75, 95]) if len(hc) else []
    print(f"{prefix}_{tag}.npz: {len(hn)} labels, caught {held.mean():.3f}; caught h 5/25/50/75/95%: "
          + ", ".join(f"{v:+.4f}" for v in q) + (f"; at the cap (-{(bcap if tag.startswith('cbvf_body') else cap):g}): {(np.abs(hc + (bcap if tag.startswith('cbvf_body') else cap)) < 1e-6).mean():.3f}" if tag != "plain" else ""), flush=True)


if __name__ == "__main__":
  main(*sys.argv[1:])
