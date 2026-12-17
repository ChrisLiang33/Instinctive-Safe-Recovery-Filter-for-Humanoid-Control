"""Train the safety map h(x) on a label set. h <= 0 is safe.

    python -m safe_recovery.safety_map.train labels.npz out/seed0 --epochs 300 --margin 0 --sign 1 --floor-clamp 10 \
        --stop-on size --seed 0 --split-seed 0

These are the settings of the released map; it is the one of three seeds with the lowest stop-set loss.

Network  an MLP (256-256-256, SiLU, standardised inputs) reads 34 numbers: the 33 of features.py and the floor gap of
         floor_gap.py. The map is symmetric by construction, h(x) = min(Net(x), Net(mirror(x))), so it takes 35
         columns: the 34 and the mirrored rule's floor gap, which the mirror swaps with the first one.
Target   labels span several orders of magnitude, so the network learns z = asinh(h / 0.1) and h = 0.1 sinh(z). This
         keeps the sign and the detail near zero, and it is monotone, so the min commutes with it.
Loss     the squared error of z, plus --sign times a softplus loss on the side of zero alone. In the second term the
         safe and the unsafe states weigh the same in total (change this with --strict or --ratio).
Floor    with --floor-clamp, each side of the mirror is raised to at least that value where its floor gap is <= 0, so a
         robot with a forbidden part on the floor always reads unsafe.
Split    by episode, since states of one episode are near copies. A fifth of each clip's episodes is held out for the
         reported numbers, and an eighth of the rest is the stop set, which picks the epoch to keep.

Two kinds of label sets are read. A direct set (from label.py) holds f, the map's own 35 columns. The loss is then taken
on the map's output, after the clamp and the min, because its labels are about the robot and not about one side of it.
A set of planner states holds x58; the loss is then taken on the network before the mirror, because the planner's plans
use the right hand only. Such a set needs --floor to add the floor gaps.

Writes out/map.pt (TorchScript: the map's columns in, h out, mirror and clamp included), out/map.json (settings and
metrics) and out/val.csv (the label and the prediction of every held-out state).
"""
import argparse
import json
import os
import zlib

import numpy as np
import torch

from safe_recovery.safety_map.features import HEIGHT_PERM, HEIGHT_SIGN, VEL_PERM, VEL_SIGN, block_mirror, features, mirror_matrix

SCALE = 0.1


class Net(torch.nn.Module):
  def __init__(self, n_in, width=256, depth=3):
    super().__init__()
    layers, k = [], n_in
    for _ in range(depth):
      layers += [torch.nn.Linear(k, width), torch.nn.SiLU()]
      k = width
    layers.append(torch.nn.Linear(k, 1))
    self.body = torch.nn.Sequential(*layers)

  def forward(self, x):
    return self.body(x).squeeze(-1)


class MapH(torch.nn.Module):
  """h(f) = 0.1 sinh(min(Net(f), Net(mirror(f)))). f holds the map's columns: the features of features.py, then the two
  floor gaps when the map reads them."""

  def __init__(self, net, mean, std, P, n_net: int = -1):
    super().__init__()
    self.net = net
    self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
    self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
    self.register_buffer("P", torch.as_tensor(P, dtype=torch.float32))
    self.scale: float = SCALE
    self.n_net: int = int(P.shape[0]) if n_net < 0 else n_net     # the network reads the first n_net columns: all but the mirrored rule's floor gap
    self.floor_h: float = 0.0                                      # --floor-clamp: a side's h is at least this when its floor gap is <= 0 (0: off)

  def z(self, f):
    """The network's output for one side, in z."""
    return self.net((f[..., :self.n_net] - self.mean) / self.std)

  def side(self, f):
    """One side of the mirror: 0.1 sinh(Net(f)), raised to floor_h when f's floor gap (column n_net - 1) is <= 0."""
    h = self.scale * torch.sinh(self.z(f))
    if self.floor_h > 0.0:
      h = torch.where(f[..., self.n_net - 1] <= 0.0, torch.clamp(h, min=self.floor_h), h)
    return h

  def forward(self, f):
    return torch.minimum(self.side(f), self.side(f @ self.P.T))


def zmap_of(model, f, floor_h):
  """z of the map as it is used: each side raised to the floor value where its own floor gap is <= 0, then the min
  over the mirror. The map's h is 0.1 sinh of this."""
  zf = float(np.arcsinh(floor_h / SCALE))

  def side(g):
    z = model.z(g)
    return torch.where(g[..., model.n_net - 1] <= 0.0, torch.clamp(z, min=zf), z) if floor_h > 0 else z

  return torch.minimum(side(f), side(f @ model.P.T))


def split(episode, clip, seed):
  """Two masks over the states, (held out, stop): a fifth of each clip's episodes is held out for the reported numbers,
  and an eighth of the rest is kept out of training to pick the epoch, so the held-out states never choose anything.
  Each clip draws from its own random stream (the seed and the clip's name), so it keeps the same held-out episodes when
  other clips are added to the set."""
  held, stop = set(), set()
  for c in np.unique(clip):
    rng = np.random.default_rng([seed, zlib.crc32(str(c).encode())])
    eps = np.unique(episode[clip == c])
    rng.shuffle(eps)
    k = max(1, len(eps) // 5)
    held.update(eps[:k].tolist())
    stop.update(eps[k:k + max(1, (len(eps) - k) // 8)].tolist())
  return np.array([e in held for e in episode]), np.array([e in stop for e in episode])


def report(name, h, z_pred, kind):
  """Print and return how the predicted z agrees with the labels h. kind marks the floor-labelled states."""
  safe_true = h <= 0
  safe_pred = z_pred <= 0
  unsafe = ~safe_true
  out = dict(states=int(len(h)), safe=int(safe_true.sum()), unsafe=int(unsafe.sum()),
             agree=float((safe_true == safe_pred).mean()),
             false_safe=float((safe_pred & unsafe).sum() / max(unsafe.sum(), 1)),        # called safe, labelled unsafe: the dangerous error
             false_unsafe=float((~safe_pred & safe_true).sum() / max(safe_true.sum(), 1)),
             false_safe_near=float((safe_pred & unsafe & (h < 1.0)).sum() / max((unsafe & (h < 1.0)).sum(), 1)),
             false_safe_far=float((safe_pred & (h >= 1.0)).sum() / max((h >= 1.0).sum(), 1)),
             floor_called_unsafe=float((~safe_pred[kind == "floor"]).mean()) if (kind == "floor").any() else float("nan"),
             z_mae=float(np.abs(np.arcsinh(h / SCALE) - z_pred).mean()))
  print(f"  {name:14s} states {out['states']:5d} (safe {out['safe']}): agree {out['agree']:.3f}; called safe though unsafe {out['false_safe']:.3f} "
        f"(near, h < 1: {out['false_safe_near']:.3f}; far, h >= 1: {out['false_safe_far']:.3f}); called unsafe though safe {out['false_unsafe']:.3f}; "
        f"floor states called unsafe {out['floor_called_unsafe']:.3f}; error in z {out['z_mae']:.3f}")
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("dataset", help="the label set (.npz)")
  ap.add_argument("out", help="the folder to write")
  ap.add_argument("--speeds", action="store_true", help="planner states: read the 23 joint speeds too")
  ap.add_argument("--epochs", type=int, default=400)
  ap.add_argument("--seed", type=int, default=0, help="the network's initial weights and the batch order")
  ap.add_argument("--margin", type=float, default=0.5, help="push the targets this far from zero, in z: safe ones to at most -margin, unsafe ones to at least +margin")
  ap.add_argument("--sign", type=float, default=0.0, help="weight of the loss on the side of zero")
  ap.add_argument("--strict", type=float, default=1.0, help="in the sign term, total weight of the unsafe class against the safe one")
  ap.add_argument("--drop-leaps", action="store_true", help="planner states: do not train on upright safe states whose plan is in the air for more than 0.3 s")
  ap.add_argument("--kin", default="", help="planner states: an .npz with the heights of both soles and both hand balls, to append to the inputs")
  ap.add_argument("--kin-vel", action="store_true", help="with --kin: append the velocities of those points too")
  ap.add_argument("--cap", type=float, default=0.0, help="cap the unsafe labels at this h before the asinh (0: no cap)")
  ap.add_argument("--mse", type=float, default=1.0, help="weight of the squared error of z (0: the sign term alone, a classifier)")
  ap.add_argument("--width", type=int, default=256, help="units per hidden layer")
  ap.add_argument("--depth", type=int, default=3, help="number of hidden layers")
  ap.add_argument("--wd", type=float, default=1e-4, help="weight decay")
  ap.add_argument("--train-frac", type=float, default=1.0, help="train on this share of each clip's training episodes")
  ap.add_argument("--keep-leaps", action="store_true", help="undo --drop-leaps")
  ap.add_argument("--floor", default="", help="planner states: floor_gap.py's output, which makes the floor gap the network's last input")
  ap.add_argument("--floor-clamp", type=float, default=0.0, help="h is at least this on a side of the mirror whose floor gap is <= 0 (0: off)")
  ap.add_argument("--off-floor", action="store_true", help="leave the states labelled 'floor' out of training and the stop set")
  ap.add_argument("--ratio", type=float, default=0.0, help="weight of one unsafe state against one safe state in the sign term (sets --strict; 0: off)")
  ap.add_argument("--stop-on", choices=("loss", "size"), default="loss", help="pick the epoch on the whole loss, or on the squared error of z alone (size)")
  ap.add_argument("--split-seed", type=int, default=0, help="the draw of the held-out and stop sets; keep it the same for every --seed, and 0 for check.py")
  ap.add_argument("--emph", default="", help="direct sets: weigh regions of the states more, e.g. squat=3,tip=30 (regions: squat, squat_caught, tip, tip_all)")
  a = ap.parse_args()
  a.drop_leaps = a.drop_leaps and not a.keep_leaps
  os.makedirs(a.out, exist_ok=True)
  torch.manual_seed(a.seed)
  d = np.load(a.dataset, allow_pickle=False)
  h, episode, clip, kind = d["h"], d["episode"], d["clip"], d["kind"]
  direct = "f" in d.files              # labels from label.py: the map's own 35 columns, floor gaps included
  assert a.floor_clamp == 0.0 or a.floor or direct, "--floor-clamp needs the floor gaps: a direct set, or --floor"
  if direct:
    assert not (a.speeds or a.kin or a.floor), "a set with the map's own columns takes none of --speeds, --kin, --floor"
    f = d["f"].astype(np.float64)
    P = block_mirror(mirror_matrix(33), np.array([1, 0]), np.ones(2))
    height = f[:, 9]
  else:
    x58 = d["x58"]
    f = features(x58[:, :35], x58[:, 35:58] if a.speeds else None)
    P = mirror_matrix(f.shape[1])
    height = x58[:, 8]
  if a.kin:
    k = np.load(a.kin)
    assert (k["episode"] == episode).all() and (k["snapshot"] == d["snapshot"]).all(), "the --kin file was made from another set"
    f, P = np.concatenate([f, k["heights"]], axis=1), block_mirror(P, HEIGHT_PERM, HEIGHT_SIGN)
    if a.kin_vel:
      f, P = np.concatenate([f, k["vel"]], axis=1), block_mirror(P, VEL_PERM, VEL_SIGN)
  n_net = f.shape[1] - 1 if direct else f.shape[1]
  if a.floor:                                                # appended last: the network reads all columns but the mirrored rule's gap
    g = np.load(a.floor)
    assert (g["episode"] == episode).all() and (g["snapshot"] == d["snapshot"]).all(), "the --floor file was made from another set"
    f = np.concatenate([f, g["gap"][:, None], g["gap_mirror"][:, None]], axis=1)
    P = block_mirror(P, np.array([1, 0]), np.ones(2))
    n_net = f.shape[1] - 1
  z = np.arcsinh((np.minimum(h, a.cap) if a.cap > 0 else h) / SCALE)
  z = np.where(h <= 0, np.minimum(z, -a.margin), np.maximum(z, a.margin))   # keep the targets out of the band |z| < margin
  val, stop = split(episode, clip, a.split_seed)
  flight = d["flight"] if "flight" in d.files else np.full(len(h), np.nan)
  leap = (kind == "safe") & (np.nan_to_num(flight) > 0.3) & (height >= 0.5)   # upright and labelled safe, but the plan is in the air for more than 0.3 s
  dropped = leap if a.drop_leaps else np.zeros(len(h), bool)
  if a.off_floor:
    dropped = dropped | (kind == "floor")
  train = ~val & ~stop & ~dropped
  if a.train_frac < 1.0:                                     # fewer training episodes, the same held-out ones
    rng = np.random.default_rng(1000 + a.seed)
    keep = set()
    for c in np.unique(clip):
      eps = np.unique(episode[train & (clip == c)])
      keep.update(rng.choice(eps, size=max(1, int(round(a.train_frac * len(eps)))), replace=False).tolist())
    train = train & np.isin(episode, list(keep))
  stop = stop & ~dropped                                     # the stop set follows the training set's selection
  mean, std = f[train, :n_net].mean(0), f[train, :n_net].std(0) + 1e-6
  dev = "cuda:0" if torch.cuda.is_available() else "cpu"
  net = Net(n_net, a.width, a.depth).to(dev)
  model = MapH(net, mean, std, P, n_net).to(dev)
  F = torch.as_tensor(f, dtype=torch.float32, device=dev)
  Z = torch.as_tensor(z, dtype=torch.float32, device=dev)
  Y = torch.as_tensor(np.where(h > 0, 1.0, -1.0), dtype=torch.float32, device=dev)
  share_unsafe = float((h[train] > 0).mean())
  if a.ratio > 0:
    a.strict = a.ratio * share_unsafe / (1.0 - share_unsafe)
    print(f"--ratio {a.ratio:g}: unsafe share of training {share_unsafe:.4f}, so --strict {a.strict:.4f}")
  Wc =torch.as_tensor(np.where(h > 0, a.strict * 0.5 / share_unsafe, 0.5 / (1.0 - share_unsafe)), dtype=torch.float32, device=dev)
  wr = np.ones(len(h))
  if a.emph:                                                 # weigh some regions more, in the loss and in the stop-set error
    assert direct, "--emph needs a set with the map's own columns (label.py)"
    src = np.array([str(s) for s in d["source_names"]])[d["source"]]
    ordinary = ~d["fall"] & np.isin(src, ["base", "tracker", "base_low", "tracker_low"])
    low = (d["z"] < 0.6) | (d["lean"] > 30.0)
    fwd = np.degrees(np.arcsin(np.clip(f[:, 0], -1.0, 1.0)))   # forward lean: gravity's forward part in the pelvis frame
    band = (d["z"] >= 0.6) & (fwd >= 30.0) & (fwd <= 35.0)
    regions = dict(squat=ordinary & low, squat_caught=ordinary & low & (h <= 0), tip=band & (f[:, 3] > 0) & (h > 0), tip_all=band)
    for spec in a.emph.split(","):
      k, v = spec.split("=")
      wr = np.where(regions[k], np.maximum(wr, float(v)), wr)
      print(f"--emph {k}={v}: {int((regions[k] & train).sum())} training states ({int((regions[k] & train & (h > 0)).sum())} not caught), "
            f"{int((regions[k] & stop).sum())} in the stop set, {int((regions[k] & val).sum())} held out")
  Wr = torch.as_tensor(wr, dtype=torch.float32, device=dev)

  def loss_of(b, size_only=False):
    zb = zmap_of(model, F[b], a.floor_clamp) if direct else model.z(F[b])
    wb = Wr[b]
    size = (wb * (zb - Z[b]) ** 2).sum() / wb.sum()
    if size_only:
      return size
    loss = a.mse * size
    if a.sign > 0:
      loss = loss + a.sign * (wb * Wc[b] * torch.nn.functional.softplus(-Y[b] * zb / 0.25)).sum() / wb.sum()
    return loss

  tr, va, st = (torch.as_tensor(np.where(s)[0], device=dev) for s in (train, val, stop))
  opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=a.wd)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
  best, best_state, batch = float("inf"), None, 1024
  for epoch in range(a.epochs):
    net.train()
    perm = tr[torch.randperm(len(tr), device=dev)]
    for i in range(0, len(perm), batch):
      b = perm[i:i + batch]
      loss = loss_of(b)
      opt.zero_grad()
      loss.backward()
      opt.step()
    sched.step()
    net.eval()
    with torch.no_grad():
      sl = float(loss_of(st, size_only=a.stop_on == "size"))
    if sl < best:
      best, best_state, best_epoch = sl, {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch
    if epoch % 50 == 0 or epoch == a.epochs - 1:
      with torch.no_grad():
        tl, vl = float(loss_of(tr)), float(loss_of(va))
      print(f"epoch {epoch:4d}: loss, training {tl:.4f}, stop set {sl:.4f}, held out {vl:.4f}")
  net.load_state_dict(best_state)
  net.eval()
  with torch.no_grad():
    if direct:                                                # direct labels are the map's own: report the map as it is used
      zn = zmap_of(model, F, a.floor_clamp).cpu().numpy()
      zm = zn
    else:
      zn = model.z(F).cpu().numpy()                           # the network alone, against the planner's labels (right hand)
      zm = model.z(F @ model.P.T).cpu().numpy()               # the network on the mirrored state (left hand)
  print(f"{len(h)} states ({int(val.sum())} held out, {len(np.unique(episode[val]))} episodes; {int(stop.sum())} in the stop set, "
        f"{len(np.unique(episode[stop]))} episodes; {int(leap.sum())} upright leaps labelled safe, "
        f"{'left out of' if a.drop_leaps else 'kept in'} training; {int((kind == 'floor').sum())} floor-labelled, "
        f"{'left out of' if a.off_floor else 'kept in'} training; {int(train.sum())} trained on); network inputs {n_net} (map columns {f.shape[1]}); epoch kept {best_epoch} (stop-set loss {best:.4f})")
  print("the fit against the labels:")
  metrics = dict(train=report("training", h[train], zn[train], kind[train]), held_out=report("held out", h[val], zn[val], kind[val]),
                 held_out_no_leaps=report("held out, no leaps", h[val & ~leap], zn[val & ~leap], kind[val & ~leap]),
                 train_off_floor=report("training, off floor", h[train & (kind != "floor")], zn[train & (kind != "floor")], kind[train & (kind != "floor")]),
                 held_out_off_floor=report("held out, off floor", h[val & (kind != "floor")], zn[val & (kind != "floor")], kind[val & (kind != "floor")]),
                 leaps_held_out=dict(states=int((val & leap).sum()), called_safe=float((zn[val & leap] <= 0).mean()) if (val & leap).any() else float("nan")))
  print(f"  held-out upright leaps labelled safe: {metrics['leaps_held_out']['states']}, called safe {metrics['leaps_held_out']['called_safe']:.3f}")
  zl = np.arcsinh(h / SCALE)                                  # the size of the labels in z, before the margin
  u = val & (kind != "floor") & (h > 0)
  s = val & (h <= 0)
  metrics["size"] = dict(unsafe_off_floor_corr=float(np.corrcoef(zl[u], zn[u])[0, 1]), unsafe_off_floor_label_median=float(np.median(h[u])),
                         unsafe_off_floor_net_median=float(np.median(SCALE * np.sinh(zn[u]))), inside_corr=float(np.corrcoef(h[s], SCALE * np.sinh(zn[s]))[0, 1]))
  print(f"  the size, held out: off-floor unsafe, correlation of z {metrics['size']['unsafe_off_floor_corr']:.3f}, median h label {metrics['size']['unsafe_off_floor_label_median']:.3f}, "
        f"Net {metrics['size']['unsafe_off_floor_net_median']:.3f}; inside, correlation of h {metrics['size']['inside_corr']:.3f}")
  metrics["by_clip"] = {}
  for c in np.unique(clip):
    s = val & (clip == c)
    if s.any():
      metrics["by_clip"][str(c)] = report(str(c)[:14], h[s], zn[s], kind[s])
  hmin = np.minimum(zn, zm)
  flips = (zn > 0) & (hmin <= 0)
  print(f"the mirror: held-out states that Net calls unsafe but whose mirror it calls safe (the left hand would catch them): "
        f"{int(flips[val].sum())} of {int((zn[val] > 0).sum())}")
  metrics["mirror_flips_held_out"] = int(flips[val].sum())
  hmap = SCALE * np.sinh(hmin)                                # the saved map's h: the min over the mirror
  if a.floor_clamp > 0:
    model.floor_h = float(a.floor_clamp)
    with torch.no_grad():
      hmap = model(F).cpu().numpy()
    zmap = np.arcsinh(hmap / SCALE)
    print(f"the saved map, with the floor clamp (h at least {a.floor_clamp:g} on a side whose floor gap is <= 0):")
    metrics["map_clamped"] = dict(held_out=report("held out", h[val], zmap[val], kind[val]),
                                  held_out_off_floor=report("held out, off floor", h[val & (kind != "floor")], zmap[val & (kind != "floor")], kind[val & (kind != "floor")]))
  scripted = torch.jit.script(model.cpu())
  scripted.save(os.path.join(a.out, "map.pt"))
  check = torch.jit.load(os.path.join(a.out, "map.pt"))
  with torch.no_grad():
    hh = check(torch.as_tensor(f[:256], dtype=torch.float32)).numpy()
  assert np.allclose(hh, hmap[:256], atol=1e-4, rtol=1e-4), "the saved map disagrees with the trained one"
  json.dump(dict(dataset=os.path.abspath(a.dataset), direct=bool(direct), inputs=int(n_net), columns=int(f.shape[1]), floor=a.floor, floor_clamp=a.floor_clamp, off_floor=bool(a.off_floor), ratio=a.ratio, stop_on=a.stop_on, split_seed=a.split_seed, emph=a.emph, speeds=bool(a.speeds), scale=SCALE, margin=a.margin, sign=a.sign, strict=a.strict, drop_leaps=bool(a.drop_leaps), epochs=a.epochs, seed=a.seed,
                 kin=a.kin, kin_vel=bool(a.kin_vel), cap=a.cap, mse=a.mse, width=a.width, depth=a.depth, wd=a.wd, train_frac=a.train_frac,
                 epoch_kept=int(best_epoch), stop_states=int(stop.sum()), train_states=int(train.sum()),
                 features="safety_map/features.py: gravity in the pelvis frame (3), linear and angular momentum per unit mass in the pelvis frame (6), "
                          "pelvis height (1), 23 joint angles" + (", 23 joint speeds" if a.speeds else "")
                          + ("; safety_map/floor_gap.py: the floor gap (the network's 34th input) and the mirrored rule's gap (for the mirror only)" if (a.floor or direct) else ""),
                 output="h = 0.1 sinh(min(Net(f), Net(mirror f))); h <= 0 safe"
                        + (f"; each side raised to at least {a.floor_clamp:g} where its floor gap is <= 0" if a.floor_clamp > 0 else ""), metrics=metrics), open(os.path.join(a.out, "map.json"), "w"), indent=1)
  import csv
  with open(os.path.join(a.out, "val.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["episode", "clip", "snapshot", "kind", "h_label", "h_net", "h_map"])
    for i in np.where(val)[0]:
      w.writerow([int(episode[i]), clip[i], int(d["snapshot"][i]), kind[i], repr(float(h[i])), repr(float(SCALE * np.sinh(zn[i]))), repr(float(hmap[i]))])
  print(f"saved {a.out}/map.pt, map.json, val.csv")


if __name__ == "__main__":
  main()
