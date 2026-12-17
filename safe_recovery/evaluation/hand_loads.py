"""Hand loads during a catch: how hard the hand balls hit the floor, how hard the floor pushes back, and how hard the
shoulder and elbow motors work. HandRecorder measures them inside a test, and the command line summarizes saved files.

    python -m safe_recovery.evaluation.hand_loads push <push.npz> [<push.npz> ...]    files of evaluation/pushes.py --hands
    python -m safe_recovery.evaluation.hand_loads grid <grid.npz>                     a grid of starts, see grid()

Measured at every 5 ms physics step until the robot's first forbidden touch, for the left and right hand balls:
  touchdown      the ball comes within 1 cm of the floor after being 2 cm or more above it (or after the run's start).
                 Its speed is the larger downward speed of that physics step and the one before. Every touchdown is kept
  contact force  the floor's total force on each ball, the largest value of the run
  arm torque     each shoulder and elbow motor's largest torque of the run, in N m and as a share of its peak
MuJoCo's contact is soft (a ball sinks in by a few mm), so a padded ball on a real floor will see a different force
profile at the same touchdown speed.
"""
import os
import sys

import numpy as np

SENSOR = "hand_ball_floor"
BALL_GEOMS = (r"^left_hand_ball_collision$", r"^right_hand_ball_collision$")
NEAR, REARM = 0.01, 0.02        # m: a touchdown counts below NEAR, and the next one only after the ball was above REARM
EARLY = 0.4                     # s: touchdowns this soon after the backup took over are reported separately


def add_hand_sensor(cfg):
  """Adds a contact sensor to the config: the floor's force on each hand ball at every physics step."""
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  s = ContactSensorCfg(name=SENSOR, primary=ContactMatch(mode="geom", pattern=BALL_GEOMS, entity="robot"),
                       secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found", "force"), reduce="netforce",
                       num_slots=1, history_length=int(cfg.decimation))
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (s,)
  return cfg


class HandRecorder:
  """Per robot: the touchdowns of both balls, each ball's largest floor force, each arm motor's largest torque.

  Build the environment with add_hand_sensor, call hook once, set .on, and call step() after every control step. Robots
  with .alive False are no longer measured."""

  def __init__(self, base):
    import torch
    from safe_recovery.backup.env import _peaks
    self.base = base
    ent = base.scene["robot"]
    n, dev = base.num_envs, base.device
    names = list(ent.actuator_names)
    self.arm = [i for i, x in enumerate(names) if ("shoulder" in x or "elbow" in x)]
    self.arm_names = [names[i] for i in self.arm]
    self.peaks = _peaks(base)[self.arm]
    self.sub_dt = float(base.sim.mj_model.opt.timestep)
    self.mass = float(base.sim.mj_model.body_mass.sum())       # the world and the floor have no mass
    self.alive = torch.ones(n, dtype=torch.bool, device=dev)
    self.on = False
    self.reset()

  def reset(self):
    import torch
    n, dev = self.base.num_envs, self.base.device
    self.alive[:] = True
    self.t = 0
    self.armed = torch.ones(n, 2, dtype=torch.bool, device=dev)
    self.prev_down = torch.zeros(n, 2, device=dev)
    self.force = torch.zeros(n, 2, device=dev)
    self.torque = torch.zeros(n, len(self.arm), device=dev)
    self.ev = []                                 # (robot, ball, substep, speed) per touchdown

  def substep(self):
    """Before each physics step: the touchdowns and the arm torques."""
    import torch
    from safe_recovery.backup.env import part_points
    if not self.on:
      return
    h, _, v = part_points(self.base)
    hb, down = h[:, 2:], (-v[:, 2:, 2]).clamp(min=0.0)
    a = self.alive.unsqueeze(-1)
    hit = self.armed & (hb <= NEAR) & a
    if bool(hit.any()):
      r, b = torch.nonzero(hit, as_tuple=True)
      sp = torch.maximum(down, self.prev_down)[r, b]
      self.ev.append(torch.stack([r.float(), b.float(), torch.full_like(sp, float(self.t)), sp], -1))
    self.armed = torch.where(hit, torch.zeros_like(self.armed), self.armed | (hb >= REARM))
    self.prev_down = down
    tq = self.base.scene["robot"].data.actuator_force[:, self.arm].abs()
    self.torque = torch.where(a, torch.maximum(self.torque, tq), self.torque)
    self.t += 1

  def step(self):
    """After each control step: the largest floor force on each ball over its physics steps."""
    import torch
    if not self.on:
      return
    f = self.base.scene.sensors[SENSOR].data.force_history       # (n, 2, decimation, 3)
    m = f.norm(dim=-1).max(-1).values
    self.force = torch.where(self.alive.unsqueeze(-1), torch.maximum(self.force, m), self.force)

  def result(self, prefix="hand_"):
    """The arrays to save: one entry per touchdown (ev_*) and one per robot (force, torque)."""
    import torch
    ev = torch.cat(self.ev).cpu().numpy() if self.ev else np.zeros((0, 4), np.float32)
    return {f"{prefix}ev_robot": ev[:, 0].astype(np.int32), f"{prefix}ev_ball": ev[:, 1].astype(np.int8),
            f"{prefix}ev_t": (ev[:, 2] * self.sub_dt).astype(np.float32), f"{prefix}ev_speed": ev[:, 3].astype(np.float32),
            f"{prefix}force": self.force.cpu().numpy(), f"{prefix}torque": self.torque.cpu().numpy(),
            f"{prefix}arm_names": np.array(self.arm_names), f"{prefix}arm_peaks": self.peaks.cpu().numpy(),
            f"{prefix}mass": np.array([self.mass])}


def hook(base, rec):
  """Makes the environment call rec.substep() before every physics step."""
  for term in base.action_manager._terms.values():
    inner = term.apply_actions

    def apply(inner=inner):
      rec.substep()
      inner()
    term.apply_actions = apply


def _q(x):
  if len(x) == 0:
    return "none"
  return f"median {np.median(x):.2f}, p95 {np.quantile(x, 0.95):.2f}, max {np.max(x):.2f}"


def summary(g, robots, t0=None, label=""):
  """One block of numbers as text. g(key) reads the saved arrays; robots is the mask of the runs to count; t0 is the
  time the backup took over per robot (0 for the grid, the latch for a switch), or None."""
  sp, rob, t = g("ev_speed"), g("ev_robot"), g("ev_t")
  keep = robots[rob]
  sp, rob, t = sp[keep], rob[keep], t[keep]
  lines = [f"  {label}: {int(robots.sum())} runs, {len(sp)} hand touchdowns in {len(np.unique(rob))} runs"]
  lines.append(f"    touchdown speed m/s, every touchdown: {_q(sp)}")
  if t0 is not None and len(sp):
    rel = t - t0[rob]
    e = (rel >= 0) & (rel <= EARLY)
    lines.append(f"    in the first {EARLY} s after the backup took over: {int(e.sum())} touchdowns, {_q(sp[e])}; later: {_q(sp[rel > EARLY])}")
    lines.append(f"    touchdowns over 1.5 m/s: {100 * (sp > 1.5).mean():.1f}%, over 2.0 m/s: {100 * (sp > 2.0).mean():.1f}%")
  f = g("force")[robots]
  touched = f.max(-1) > 1.0
  mg = float(g("mass")[0]) * 9.81
  fm = f.max(-1)[touched]
  lines.append(f"    peak floor force on a ball, N (runs with a ball contact): {_q(fm)}; in body weights ({mg:.0f} N): {_q(fm / mg)}")
  tq, names, pk = g("torque")[robots], [str(x) for x in g("arm_names")], g("arm_peaks")
  for grp, sel in (("shoulder", [i for i, x in enumerate(names) if "shoulder" in x]), ("elbow", [i for i, x in enumerate(names) if "elbow" in x])):
    nm = tq[:, sel].max(-1)
    share = (tq[:, sel] / pk[sel]).max(-1)
    lines.append(f"    peak {grp} torque N m: {_q(nm)}; as a share of its motor's peak: {_q(share)}; runs at 95% or more: {100 * (share >= 0.95).mean():.1f}%")
  return "\n".join(lines)


def grid(path):
  """Summarizes a test of backup policies from a grid of tipped and pushed starts in all directions. The file holds
  `policies`, `settings` ("<delay ms>:<grip>") and `copies` (runs per start), and for every "<policy>@<setting>" the
  array __held (caught or not) and the arrays of HandRecorder.result."""
  d = np.load(path)
  C = int(d["copies"][0])
  for st in d["settings"]:
    st = str(st)
    print(f"\n=== the 360 degree grid, delay {st.split(':')[0]} ms, grip {st.split(':')[1]}: tips and pushes, {C} copies each; a simulation ===")
    for name in d["policies"]:
      name = str(name)
      g = lambda k, name=name: d[f"{name}@{st}__hand_{k}"] if f"{name}@{st}__hand_{k}" in d.files else d[f"{name}@{st}__{k}"]  # noqa: E731
      held = d[f"{name}@{st}__held"]
      n = len(held)
      allr = np.ones(n, bool)
      print(summary(g, allr, np.zeros(n), f"{name}, every run"))
      print(summary(g, held, np.zeros(n), f"{name}, caught runs"))


def push(paths):
  """Summarizes files of evaluation/pushes.py --hands, one block per file and controller."""
  for path in paths:
    d = np.load(path)
    forces, dt = d["forces"], float(d["dt"][0])
    for name in d["names"]:
      name = str(name)
      if f"{name}__hand_force" not in d.files:
        continue
      g = lambda k, name=name: d[f"{name}__hand_{k}"]  # noqa: E731
      kl = d[f"{name}__k_latch"]
      t0 = np.where(kl >= 0, kl * dt, np.inf)
      print(f"\n=== {os.path.basename(path)}: {name}; a simulation ===")
      print(summary(g, forces > 0, t0, "pushed robots"))
      print(summary(g, (forces > 0) & (kl >= 0), t0, "pushed robots the backup took over"))


if __name__ == "__main__":
  cmd = sys.argv[1]
  if cmd == "grid":
    grid(sys.argv[2])
  elif cmd == "push":
    push(sys.argv[2:])
  else:
    raise SystemExit(__doc__)
