"""Sensor-only h: a small network trained by plain regression to predict the safety map's h from the robot's own
sensors. It is the "sensor-only h" ablation of the paper.

Input: the last K ticks of the gyro, gravity direction, joint angles and joint speeds. No pelvis height, world velocity,
command or action. Target: the map's h, computed from the full state and clipped to +-0.25, from the teacher's rollouts
of student/harvest.py. Noise is added here, drawn anew every epoch: uniform per tick (gyro 0.2 rad/s, gravity 0.05,
joint angles 0.01 rad, joint speeds 0.5 rad/s) and a fixed encoder offset of up to 0.01 rad per robot and joint.

The test is open loop. It replays each recorded run with the network's h in place of the map's and finds the tick where
the latch would close (first h >= 0). It reports, against the teacher's latch:
  agree    both latch within 40 ms (2 ticks) of each other, or neither latches
  early    the network latches more than 40 ms before the teacher, or where the teacher does not
  late     the network latches more than 40 ms after the teacher, or never
  false    latches after the first second, for the teacher and for the network. On ordinary clips these are false alarms
The teacher drove these runs, so this says nothing about what happens after a different call. For that, run the network
in closed loop through student/h_in_sim.py.

    python -m safe_recovery.student.supervised_h --train a.npz b.npz --test c.npz --hard d.npz \
        --windows 1,5,10 --out <folder>

Writes h_k<K>.pt for every window length and the table as table.json.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

NOISE = dict(base_ang_vel=0.2, joint_pos=0.01, joint_vel=0.5, projected_gravity=0.05, acc=1.0)
BIAS = 0.01                                      # rad: the fixed encoder offset
TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
H_CLIP = 0.25
LATE_OK = 2                                      # ticks, 40 ms: latches this close count as agreeing


def load(paths, acc=False):
  """Reads harvest files. Returns the sensor readings (robots, ticks, 52, or 55 with the accelerometer), the noise
  half-width per column, the mask of the joint-angle columns, and a dict with the rest of the record."""
  cols, width, out = None, None, {}
  S = []
  for p in paths:
    d = np.load(p)
    if cols is None:
      names, dims = [str(t) for t in d["guide_terms"]], [int(x) for x in d["guide_dims"]]
      at = np.cumsum([0] + dims)
      cols = np.concatenate([np.arange(at[names.index(t)], at[names.index(t) + 1]) for t in TERMS])
      width = np.concatenate([np.full(dims[names.index(t)], NOISE[t]) for t in TERMS] + ([np.full(3, NOISE["acc"])] if acc else []))
      jp = np.concatenate([np.full(dims[names.index(t)], t == "joint_pos") for t in TERMS] + ([np.zeros(3, bool)] if acc else []))
    S.append(np.concatenate([d["sense"][:, :, cols], d["acc"]], -1) if acc else d["sense"][:, :, cols])
    for k in ("h", "latched", "fall", "gap0", "pushed", "soon", "z", "w") + (("kinds",) if "kinds" in d.files else ()):
      out.setdefault(k, []).append(d[k])
  out = {k: np.concatenate(v) for k, v in out.items()}
  return np.concatenate(S).astype(np.float32), width.astype(np.float32), jp, out


class GRUNet(nn.Module):
  """The recurrent variant (--windows 0): reads a whole run from a zero memory and gives one h per tick."""

  def __init__(self, n_in, hidden=128):
    super().__init__()
    self.k = 0
    self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.ELU())
    self.gru = nn.GRU(hidden, hidden, batch_first=True)
    self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

  def forward(self, x):                          # x (robots, ticks, n_in); returns (robots, ticks)
    y, _ = self.gru(self.inp(x))
    return self.out(y).squeeze(-1)


class Net(nn.Module):
  """The windowed network: the last k ticks of readings in, h out."""

  def __init__(self, n_in, k, hidden=256):
    super().__init__()
    self.k = k
    self.f = nn.Sequential(nn.Linear(n_in * k, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

  def forward(self, x):                          # x (batch, k, n_in), oldest first
    return self.f(x.flatten(1)).squeeze(-1)


def noisy(S, width, jp, gen):
  """S (robots, ticks, n) with new noise on every tick and a fixed encoder offset per robot."""
  w = torch.as_tensor(width, device=S.device)
  tick = (torch.rand(S.shape, device=S.device, generator=gen) * 2 - 1) * w
  bias = (torch.rand(S.shape[0], 1, S.shape[2], device=S.device, generator=gen) * 2 - 1) * BIAS
  return S + tick + bias * torch.as_tensor(jp, device=S.device, dtype=S.dtype)


def windows(X, k):
  """(robots, ticks, n) to (robots, ticks, k, n): each tick with the k - 1 before it (the first is repeated)."""
  if k == 1:
    return X.unsqueeze(2)
  pad = X[:, :1].expand(-1, k - 1, -1)
  return torch.cat([pad, X], 1).unfold(1, k, 1).permute(0, 1, 3, 2)


def predict(net, X, mu, sd, k, chunk=256):
  """The network's h for every robot and tick of X, as (robots, ticks)."""
  out = []
  with torch.no_grad():
    if k == 0:
      for i in range(0, X.shape[0], chunk):
        out.append(net((X[i:i + chunk] - mu) / sd))
      return torch.cat(out)
    for i in range(0, X.shape[0], chunk):
      W = windows((X[i:i + chunk] - mu) / sd, k)
      out.append(net(W.flatten(0, 1)).view(W.shape[0], W.shape[1]))
  return torch.cat(out)


def bin_weights(H, bins=50):
  """The loss weights of --balance: each tick weighs 1 / the number of training ticks in its h bin, scaled to a mean of
  1 and capped at 20. Ticks near h = 0 are rare, so an unweighted fit favours the common values far below it."""
  edges = torch.linspace(-H_CLIP, H_CLIP, bins + 1, device=H.device)
  b = torch.bucketize(H.clamp(-H_CLIP, H_CLIP - 1e-6), edges[1:-1])
  n = torch.bincount(b.flatten(), minlength=bins).float()
  w = 1.0 / n[b]
  w = w / w.mean()
  return w.clamp(max=20.0) / w.clamp(max=20.0).mean()


def fit(S, H, width, jp, k, epochs, seed, dev, balance=False):
  """Trains one network with a window of k ticks (0: the GRU). Returns (network, input mean, input spread)."""
  torch.manual_seed(seed)
  gen = torch.Generator(device=dev).manual_seed(seed)
  S = torch.as_tensor(S, device=dev)
  H = torch.as_tensor(np.clip(H, -H_CLIP, H_CLIP), device=dev)
  mu = S.flatten(0, 1).mean(0)
  sd = S.flatten(0, 1).std(0) + torch.as_tensor(width, device=dev) + 1e-3
  net = GRUNet(S.shape[-1]).to(dev) if k == 0 else Net(S.shape[-1], k).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=1e-3)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
  R, T = H.shape
  Wt = bin_weights(H) if balance else torch.ones_like(H)
  if k == 0:                                     # the GRU: whole runs, 64 robots a batch
    for ep in range(epochs):
      X = (noisy(S, width, jp, gen) - mu) / sd
      perm = torch.randperm(R, device=dev, generator=gen)
      tot = 0.0
      for i in range(0, R, 64):
        r = perm[i:i + 64]
        loss = (Wt[r] * (net(X[r]) - H[r]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += float(loss.detach()) * len(r)
      sched.step()
      print(f"    gru epoch {ep + 1:2d}/{epochs}: train {'weighted ' if balance else ''}rmse {np.sqrt(tot / R):.4f}", flush=True)
    return net, mu, sd
  for ep in range(epochs):
    X = windows((noisy(S, width, jp, gen) - mu) / sd, k)              # (R, T, k, n) as a view
    perm = torch.randperm(R * T, device=dev, generator=gen)
    tot = 0.0
    for i in range(0, R * T, 8192):
      idx = perm[i:i + 8192]
      r, t = idx // T, idx % T
      loss = (Wt[r, t] * (net(X[r, t]) - H[r, t]) ** 2).mean()
      opt.zero_grad()
      loss.backward()
      opt.step()
      tot += float(loss.detach()) * len(idx)
    sched.step()
    print(f"    k {k:2d} epoch {ep + 1:2d}/{epochs}: train {'weighted ' if balance else ''}rmse {np.sqrt(tot / (R * T)):.4f}", flush=True)
  return net, mu, sd


def first(b):
  """The first True tick of each robot in b (robots, ticks), -1 if none."""
  k = b.argmax(1)
  return np.where(b.any(1), k, -1)


def agree(kt, ks):
  """kt, ks: the latch ticks of the teacher and of the network, -1 for none. Returns the masks (agree, early, late)."""
  both = (kt >= 0) & (ks >= 0) & (np.abs(ks - kt) <= LATE_OK)
  none = (kt < 0) & (ks < 0)
  early = (ks >= 0) & ((kt < 0) | (ks < kt - LATE_OK))
  late = (kt >= 0) & ((ks < 0) | (ks > kt + LATE_OK))
  return both | none, early, late


def gate(name, hs, rec, blend, dt):
  """Compares the network's latch (from hs, its h) with the teacher's on one test set. Returns a dict of numbers: the
  errors in h and w before the teacher's latch, and one entry per group of runs."""
  h = rec["h"]
  kt = first(rec["latched"])
  ks = first(hs >= 0.0)
  upright = (rec["gap0"] > 0).all(-1)
  ok, early, late = agree(kt, ks)
  one_s = int(round(1.0 / dt))
  before = np.arange(h.shape[1])[None, :] < np.where(kt >= 0, kt, h.shape[1])[:, None]
  near = before & (h > -0.1) & (h < 0.05)
  err = np.abs(np.clip(h, -H_CLIP, H_CLIP) - hs)
  x = np.clip((hs - blend) / -blend, 0.0, 1.0)
  ws = x * x * (3 - 2 * x)
  xt = np.clip((h - blend) / -blend, 0.0, 1.0)
  wt = xt * xt * (3 - 2 * xt)
  rows = {"set": name, "robots": int(len(kt)), "mae_before_latch": float(err[before].mean()),
          "mae_near_line": float(err[near].mean()) if near.any() else float("nan"),
          "w_gap_before_latch": float(np.abs(ws - wt)[before].mean())}
  groups = {}
  if "kinds" in rec:
    for kd in ("squat", "lunge", "jump", "fall"):
      groups[kd] = rec["kinds"] == kd
  else:
    groups["falls upright"] = rec["fall"] & upright
    groups["pre-fall"] = rec["fall"] & upright & rec["soon"]
    groups["pushed, not a fall clip"] = rec["pushed"] & ~rec["fall"] & upright
    groups["ordinary, no push"] = ~rec["pushed"] & ~rec["fall"] & upright
  for g, m in groups.items():
    if not m.any():
      continue
    d = ks[m] - kt[m]
    bothl = (kt[m] >= 0) & (ks[m] >= 0)
    rows[g] = dict(robots=int(m.sum()), teacher_latched=float(100 * (kt[m] >= 0).mean()), student_latched=float(100 * (ks[m] >= 0).mean()),
                   agree_40ms=float(100 * ok[m].mean()), early=float(100 * early[m].mean()), late=float(100 * late[m].mean()),
                   median_gap_ms=float(np.median(d[bothl]) * dt * 1000) if bothl.any() else float("nan"),
                   teacher_false=float(100 * (kt[m] >= one_s).mean()), student_false=float(100 * (ks[m] >= one_s).mean()))
  return rows


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--train", nargs="+", required=True, help="files of student/harvest.py")
  ap.add_argument("--test", nargs="+", required=True, help="held-out files of harvest.py, --mode clips")
  ap.add_argument("--hard", nargs="*", default=[], help="held-out files of harvest.py, --mode hard")
  ap.add_argument("--windows", default="1,5,10", help="window lengths in ticks, one network each; 0 trains the GRU")
  ap.add_argument("--epochs", type=int, default=8)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--balance", action="store_true", help="weigh rare values of h more (bin_weights)")
  ap.add_argument("--acc", action="store_true", help="also read the pelvis accelerometer (h_in_sim.py does not support it)")
  ap.add_argument("--out", required=True)
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  dev = "cuda:0" if torch.cuda.is_available() else "cpu"
  S, width, jp, tr = load(a.train, a.acc)
  blend = float(np.load(a.train[0])["blend"][0])
  dt = float(np.load(a.train[0])["dt"][0])
  print(f"train: {S.shape[0]} robots x {S.shape[1]} ticks, {S.shape[2]} sensor numbers; blend {blend:+.4g}", flush=True)
  tests = [("clips", *load(a.test, a.acc))]
  if a.hard:
    tests.append(("hard commands", *load(a.hard, a.acc)))
  report = {}
  for k in [int(v) for v in a.windows.split(",")]:
    net, mu, sd = fit(S, tr["h"], width, jp, k, a.epochs, a.seed, dev, balance=a.balance)
    torch.save(dict(state=net.state_dict(), mu=mu.cpu(), sd=sd.cpu(), k=k, terms=TERMS, acc=bool(a.acc), gru=k == 0),
               os.path.join(a.out, f"h_k{k}.pt"))
    report[k] = []
    for name, St, _, _, rec in tests:
      gen = torch.Generator(device=dev).manual_seed(1234)
      X = noisy(torch.as_tensor(St, device=dev), width, jp, gen)
      hs = predict(net, X, mu, sd, k).cpu().numpy()
      report[k].append(gate(name, hs, rec, blend, dt))
    print(json.dumps(report[k], indent=1), flush=True)
  json.dump(report, open(os.path.join(a.out, "table.json"), "w"), indent=1)
  print("\n== open loop, teacher -> network: latched; agree (within 40 ms, or neither latches); early; late; false "
        "(latched after the first second) ==")
  for k, rows in report.items():
    for r in rows:
      print(f"  {'GRU          ' if k == 0 else f'window {k:2d} ticks'}  {r['set']:13s} h error {r['mae_before_latch']:.4f} (near the line {r['mae_near_line']:.4f}), "
            f"w gap {r['w_gap_before_latch']:.3f}")
      for g, v in r.items():
        if isinstance(v, dict):
          print(f"      {g:24s} ({v['robots']:4d})  latched {v['teacher_latched']:5.1f} -> {v['student_latched']:5.1f}%  agree {v['agree_40ms']:5.1f}%  "
                f"early {v['early']:4.1f}%  late {v['late']:4.1f}%  median gap {v['median_gap_ms']:+5.0f} ms  "
                f"false {v['teacher_false']:4.1f} -> {v['student_false']:4.1f}%")


if __name__ == "__main__":
  main()
