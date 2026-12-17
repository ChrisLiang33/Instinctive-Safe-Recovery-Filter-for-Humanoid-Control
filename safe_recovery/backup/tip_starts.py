"""Builds the bank of tipped robots for env.py's tip starts, on the simulator's own robot.

A tip is a standing robot held rigid, turned about the edge of its soles by the tip angle, and moving as a rigid body
that tipped over from rest: released 2 degrees past its balance point, with the speed that follows from the height its
centre of mass lost. The direction is 0 to 360 degrees from the pelvis's heading (0 forward, 90 left, 180 backward). The
edge is the sole points (the lowest point of each sole sphere) farthest out in that direction: it lies on the floor, and
its place across the direction is the mean of the points within 1 cm of the farthest.

Half the bank starts from each kind of standing robot:
  stand   the planner's standing pose, each joint moved by up to 0.05 rad
  still   a still moment of the clips: pelvis at 0.70 m or higher, moving under 0.3 m/s and turning under 0.5 rad/s,
          both soles level within 1 cm once the lower one is on the floor
Tips with a forbidden part on the floor are rejected.

Usage (joined.npz from robot/motions.py; map.pt a safety map with the floor input):
    python -m safe_recovery.backup.tip_starts build joined.npz tips.npz tips_meta.csv --map map.pt --out tip_bank.npz
    python -m safe_recovery.backup.tip_starts check joined.npz tips.npz tips_meta.csv --map map.pt

tips_meta.csv comes from planner/python/tip_starts_training.py, which makes such tips with the planner's model, and
tips.npz holds them as simulator states (safety_map/label.py tips). build takes the planner's standing pose from them.
check rebuilds every one of them here and prints how far the map inputs and the spins differ.
"""
import argparse
import math
import os

import numpy as np


G = 9.81                         # m/s^2
RELEASE = math.radians(2.0)      # how far past its balance point the robot is released
EDGE = 0.01                      # m: sole points this close to the farthest one make the edge
JOINT_NOISE = 0.05               # rad


def qmul(a, b):
  """Product of quaternions (..., 4), w first."""
  import torch
  w1, x1, y1, z1 = a.unbind(-1)
  w2, x2, y2, z2 = b.unbind(-1)
  return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def write(env, s):
  """Writes the states s (n, 59; see plan_starts.py) into the simulator and updates its kinematics."""
  from safe_recovery.safety_map.label import write_state
  return write_state(env, s)


def sole_points(base, sp):
  """(n, k, 3): the lowest point of every sole sphere, world frame; and (k,): its foot, 0 left, 1 right."""
  import torch
  from safe_recovery.tracker.barrier import _rot
  ent = base.scene["robot"]
  pose = ent.data.body_link_pose_w[:, sp.body_idx][:, sp.link_of]
  R = _rot(pose[..., 3:7])
  ends = pose[..., None, :3] + torch.einsum("nsij,sej->nsei", R, sp.ends)
  low = torch.cat([ends[..., :2], ends[..., 2:] - sp.radius[None, :, None, None]], -1)
  sole = (sp.part <= 1)
  return low[:, sole].flatten(1, 2), sp.part[sole].repeat_interleave(2)


def body_mass_props(base):
  """The whole robot's mass (n,), centre of mass (n, 3) and inertia about it (n, 3, 3), world frame."""
  import torch
  from safe_recovery.tracker.barrier import _rot
  ent = base.scene["robot"]
  d = ent.data
  bids = d.indexing.body_ids
  m = d.model.body_mass[:, bids].float().expand(base.num_envs, -1)
  I = d.model.body_inertia[:, bids].float().expand(base.num_envs, -1, -1)
  com = d.body_com_pose_w
  M = m.sum(-1)
  c = (m.unsqueeze(-1) * com[..., :3]).sum(1) / M.unsqueeze(-1)
  Ri = _rot(com[..., 3:7])
  Ib = Ri @ torch.diag_embed(I) @ Ri.transpose(-1, -2)
  r = com[..., :3] - c.unsqueeze(1)
  eye = torch.eye(3, device=base.device)
  Ip = m[..., None, None] * ((r * r).sum(-1)[..., None, None] * eye - r.unsqueeze(-1) * r.unsqueeze(-2))
  return M, c, (Ib + Ip).sum(1)


def place(env, s, sp):
  """Moves each standing state (n, 59) up or down until its lowest sole point is on the floor, and writes it into the
  simulator. Returns the moved states and the lowest height of each sole (n, 2)."""
  import torch
  base = env.unwrapped
  write(env, s)
  pts, part = sole_points(base, sp)
  dz = pts[..., 2].min(-1).values
  s = s.clone()
  s[:, 2] -= dz
  write(env, s)
  pts, part = sole_points(base, sp)
  inf = torch.full_like(pts[..., 2], float("inf"))
  soles = torch.stack([torch.where(part == k, pts[..., 2], inf).min(-1).values for k in (0, 1)], -1)
  return s, soles


def tip(env, s, psi, theta, sp, spin=None):
  """Tips the standing states s (n, 59), still and placed on the floor, by theta (n,) toward psi (n,). Both are in
  radians; psi is measured from the pelvis's heading, counter-clockwise seen from above. spin (n,) scales the angular
  speed. Returns the tipped states, the angular speeds (n,) in rad/s, and the standing robot's centre of mass angle from
  the vertical through the edge (n,), in degrees: negative while it is inside the support."""
  import torch
  base = env.unwrapped
  write(env, s)
  pts, _ = sole_points(base, sp)
  M, c, I = body_mass_props(base)
  q = s[:, 3:7]
  w0, x0, y0, z0 = q.unbind(-1)
  yaw = torch.atan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0))
  zero = torch.zeros_like(yaw)
  d = torch.stack([torch.cos(yaw + psi), torch.sin(yaw + psi), zero], -1)
  a = torch.stack([-d[:, 1], d[:, 0], zero], -1)                  # a turn about a moves the head toward d
  proj = (pts * d.unsqueeze(1)).sum(-1)
  near = proj >= proj.max(-1, keepdim=True).values - EDGE
  pivot = (pts * near.unsqueeze(-1)).sum(1) / near.sum(-1, keepdim=True)
  pivot = pivot + (proj.max(-1).values - (pivot * d).sum(-1)).unsqueeze(-1) * d    # out to the farthest point
  pivot[:, 2] = 0.0
  arm = c - pivot
  arm_d, arm_z = (arm * d).sum(-1), arm[:, 2]
  phi0 = torch.atan2(arm_d, arm_z)
  L = torch.hypot(arm_d, arm_z)
  I_a = torch.einsum("ni,nij,nj->n", a, I, a) + M * L * L
  qt = torch.cat([torch.cos(theta / 2).unsqueeze(-1), a * torch.sin(theta / 2).unsqueeze(-1)], -1)
  ct, st = torch.cos(theta), torch.sin(theta)
  r = s[:, :3] - pivot
  # Rodrigues' rotation: r cos + (a x r) sin + a (a . r)(1 - cos)
  r_new = r * ct.unsqueeze(-1) + torch.cross(a, r, dim=-1) * st.unsqueeze(-1) + a * ((a * r).sum(-1) * (1 - ct)).unsqueeze(-1)
  phi = phi0 + theta
  drop = (math.cos(RELEASE) - torch.cos(phi)).clamp(min=0.0)
  omega = torch.where(phi > RELEASE, torch.sqrt(2 * M * G * L * drop / I_a), torch.zeros_like(phi))
  if spin is not None:
    omega = omega * spin
  w = omega.unsqueeze(-1) * a
  out = s.clone()
  out[:, :3] = pivot + r_new
  out[:, 3:7] = qmul(qt, q)
  out[:, 7:10] = torch.cross(w, r_new, dim=-1)
  out[:, 10:13] = w
  out[:, 36:59] = 0.0
  return out, omega, torch.rad2deg(phi0)


def planner_stand(pool, meta, joints_sim, jidx):
  """The planner's standing robot (59,), recovered from its tips: they share one set of joint angles, and turning each
  tip's attitude back by its angle gives the standing attitude. The height is a placeholder that place() corrects."""
  import torch
  from safe_recovery.safety_map.label import quat_of
  s = pool["state"]
  J = s[:, 13:36]
  assert np.abs(J - J[0]).max() < 1e-6, "the planner's tips do not share one set of joint angles"
  psi, ang = np.radians(meta["psi"]), np.radians(meta["angle"])
  # with the stand's yaw at 0 (checked below) the tip's direction is d = (cos psi, sin psi) and its axis a = z x d
  q = torch.as_tensor(s[:, 3:7])
  a = np.stack([-np.sin(psi), np.cos(psi), np.zeros_like(psi)], -1)
  qinv = torch.as_tensor(np.concatenate([np.cos(ang / 2)[:, None], -a * np.sin(ang / 2)[:, None]], -1))
  q0 = qmul(qinv, q).numpy()
  q0 = q0 * np.sign(q0[:, :1])
  spread = np.abs(q0 - q0[0]).max()
  print(f"the planner's stand from its {len(s)} tips: attitude spread {spread:.2e} (quaternion, max)", flush=True)
  assert spread < 1e-4, "the tips do not turn back to one stand: the direction convention is off"
  st = np.zeros(59, np.float32)
  st[2] = 0.8
  st[3:7] = q0[0]
  st[13:36] = J[0]
  return st


def read_meta(path):
  """The direction psi (degrees), the tip angle (degrees) and the spin omega (rad/s) of each planner tip."""
  import csv
  rows = list(csv.DictReader(open(path)))
  return {k: np.array([float(r[k]) for r in rows]) for k in ("psi", "angle", "omega")}


def make(a):
  """The simulation and its helpers: robot entity, map inputs, floor gaps and stance points."""
  from safe_recovery.safety_map.label import make_env, tools
  n = a.robots
  env, agent = make_env(True, a.motion, a.map, n, a.seed, 1.0, play=True)
  base = env.unwrapped
  ent, mis, fg, sp = tools(base, a.map)
  return env, base, ent, mis, fg, sp


def check(a):
  """Rebuilds the planner's tips from its stand and compares their map inputs and spins with the planner's."""
  import torch
  pool = np.load(a.pool)
  meta = read_meta(a.meta)
  assert len(meta["psi"]) == len(pool["state"])
  a.robots = len(pool["state"])
  env, base, ent, mis, fg, sp = make(a)
  stand = planner_stand(pool, meta, ent.joint_names, None)
  with torch.inference_mode():
    env.reset()
    s0 = torch.as_tensor(stand, device=base.device).expand(a.robots, -1).clone()
    s0, soles = place(env, s0, sp)
    psi = torch.as_tensor(np.radians(meta["psi"]), dtype=torch.float32, device=base.device)
    th = torch.as_tensor(np.radians(meta["angle"]), dtype=torch.float32, device=base.device)
    s, omega, phi0 = tip(env, s0, psi, th, sp)
    write(env, s)
    f = mis.features()
    gaps = fg.of_entity(ent).max(-1).values
  F = torch.as_tensor(pool["f"], device=base.device)
  err = (f[:, :33] - F[:, :33]).abs()
  print(f"stand placed: soles' lowest heights {soles.min():.4f} to {soles.max():.4f} m; pelvis {float(s0[0, 2]):.4f} m "
        f"(its attitude comes from the planner's tips)", flush=True)
  for name, sl in (("gravity", slice(0, 3)), ("COM velocity", slice(3, 6)), ("L/M", slice(6, 9)), ("pelvis height", slice(9, 10)), ("joints", slice(10, 33))):
    e = err[:, sl].max(-1).values.cpu().numpy()
    print(f"  {name:14s} against the planner's tips: median {np.median(e):.2e}, max {e.max():.2e}", flush=True)
  om = omega.cpu().numpy()
  print(f"  spin: this {om.min():.3f} to {om.max():.3f} rad/s, the planner's {meta['omega'].min():.3f} to {meta['omega'].max():.3f}; "
        f"median difference {np.median(np.abs(om - meta['omega'])):.3f} rad/s; edge angle {float(phi0.min()):.1f} to {float(phi0.max()):.1f} deg", flush=True)
  print(f"  forbidden part on the floor: {int((gaps <= 0).sum())} of {a.robots}", flush=True)
  env.close()


def still_moments(motion):
  """Standing states (n, 59) from the clips' still moments, with zero velocity."""
  d = np.load(motion)
  z = d["body_pos_w"][:, 0, 2]
  v = np.linalg.norm(d["body_lin_vel_w"][:, 0], axis=-1)
  w = np.linalg.norm(d["body_ang_vel_w"][:, 0], axis=-1)
  ok = np.flatnonzero((z >= 0.70) & (v < 0.3) & (w < 0.5))
  s = np.zeros((len(ok), 59), np.float32)
  s[:, 2] = d["body_pos_w"][ok, 0, 2]
  s[:, 3:7] = d["body_quat_w"][ok, 0]
  s[:, 13:36] = d["joint_pos"][ok]
  print(f"still clip moments: {len(ok)} of {len(z)} frames qualify", flush=True)
  return s


def build(a):
  """Makes a.n tips, half from each kind of standing robot, and saves the bank."""
  import torch
  rng = np.random.default_rng(a.seed)
  pool = np.load(a.pool)
  meta = read_meta(a.meta)
  env, base, ent, mis, fg, sp = make(a)
  n = base.num_envs
  stand = planner_stand(pool, meta, ent.joint_names, None)
  lo, hi = ent.data.soft_joint_pos_limits[0, :, 0].cpu().numpy(), ent.data.soft_joint_pos_limits[0, :, 1].cpu().numpy()
  still = still_moments(a.motion)
  out = {k: [] for k in ("state", "psi", "theta", "omega", "edge", "kind", "pelvis")}
  made = {"stand": 0, "still": 0}
  tried = {"stand": 0, "still": 0}
  rejected = {"soles not flat": 0, "forbidden part on the floor": 0}
  half = a.n // 2
  while made["stand"] < half or made["still"] < a.n - half:
    kind = "stand" if made["stand"] < half else "still"
    if kind == "stand":
      s = np.repeat(stand[None], n, 0)
      s[:, 13:36] = np.clip(s[:, 13:36] + rng.uniform(-JOINT_NOISE, JOINT_NOISE, (n, 23)), lo, hi)
    else:
      s = still[rng.integers(len(still), size=n)]
    psi = rng.uniform(0.0, 2 * math.pi, n)
    th = np.radians(rng.uniform(a.first, a.last, n))
    with torch.inference_mode():
      env.reset()
      S = torch.as_tensor(s, device=base.device)
      S, soles = place(env, S, sp)
      flat = (soles.max(-1).values - soles.min(-1).values) <= 0.01
      T, omega, phi0 = tip(env, S, torch.as_tensor(psi, dtype=torch.float32, device=base.device),
                           torch.as_tensor(th, dtype=torch.float32, device=base.device), sp)
      write(env, T)
      gap = fg.of_entity(ent).max(-1).values
    ok = (flat & (gap > 0)).cpu().numpy()
    tried[kind] += n
    rejected["soles not flat"] += int((~flat).sum())
    rejected["forbidden part on the floor"] += int((flat & (gap <= 0)).sum())
    want = (half if kind == "stand" else a.n - half) - made[kind]
    idx = np.flatnonzero(ok)[:want]
    T = T.cpu().numpy()
    out["state"].append(T[idx])
    out["psi"].append(np.degrees(psi[idx]))
    out["theta"].append(np.degrees(th[idx]))
    out["omega"].append(omega.cpu().numpy()[idx])
    out["edge"].append(phi0.cpu().numpy()[idx])
    out["kind"].append(np.full(len(idx), kind))
    out["pelvis"].append(T[idx, 2])
    made[kind] += len(idx)
    print(f"{kind}: {made[kind]} made of {tried[kind]} tried", flush=True)
  env.close()
  r = {k: np.concatenate(v) for k, v in out.items()}
  np.savez_compressed(a.out, **r, joints=np.array(list(ent.joint_names)), first=np.array([a.first]), last=np.array([a.last]))
  print(f"{len(r['state'])} tip starts ({made}); rejected {rejected}; spin {r['omega'].min():.2f} to {r['omega'].max():.2f} rad/s "
        f"(median {np.median(r['omega']):.2f}); pelvis {r['pelvis'].min():.2f} to {r['pelvis'].max():.2f} m; saved {a.out}", flush=True)


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser(description="Builds or checks the bank of tipped robots for the backup policy's training.")
  ap.add_argument("cmd", choices=("build", "check"))
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("pool", help="the planner's tips as simulator states (safety_map/label.py tips)")
  ap.add_argument("meta", help="the planner's tips' directions, angles and spins (planner/python/tip_starts_training.py)")
  ap.add_argument("--map", required=True, help="a safety map with the floor input")
  ap.add_argument("--out", default="", help="build: the bank to write (.npz)")
  ap.add_argument("--n", type=int, default=40000, help="build: how many tips")
  ap.add_argument("--robots", type=int, default=4096, help="build: robots simulated at once")
  ap.add_argument("--first", type=float, default=3.0, help="build: the smallest tip angle, degrees")
  ap.add_argument("--last", type=float, default=50.0, help="build: the largest tip angle, degrees")
  ap.add_argument("--seed", type=int, default=3)
  a = ap.parse_args()
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  dict(build=build, check=check)[a.cmd](a)


if __name__ == "__main__":
  main()
