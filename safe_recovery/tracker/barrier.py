"""The safety map inside the simulator, and the barrier terms of the tracker's reward.

Safety value. `MapInSim` evaluates the safety map h on every robot at once. h <= 0 is safe, h = 0 is the boundary. It reads:
  gravity      the direction of gravity in the pelvis frame
  momentum     velocity of the centre of mass and angular momentum about it, per unit mass, in the pelvis frame
  height       pelvis height, shifted by FLOOR_SHIFT to the height convention of the map
  joints       the 23 joint angles, in the order of safety_map/features.py
  floor gaps   height of the lowest body part that may not touch the floor, for the robot and for its mirror image
h is computed once per step and shared by every term.

Switching weight. `blend` returns w: 0 while h < BLEND_FROM, rising smoothly to 1 at h = 0, and 1 above. With the run-time
switch in the training loop (switch.py) it returns the weight the motors really got in this step, latch included.

Reward and termination terms:
  BarrierValue     exp(-max(h, 0) / h_scale): 1 on every safe step, falling outside the safe set
  BarrierDecay     penalty for breaking the discrete barrier condition h_next <= (1 - gamma) h:
                   min(1, max(0, h_next - (1 - gamma) h) / d_max). Outside the safe set h has to fall by gamma per step.
                   Inside, h may move toward the boundary by at most a share gamma of the remaining margin.
  margin_charge    a ramp from 0 at h = start to 1 at h = 0, on ordinary clips only. Discourages hovering at the boundary.
  floor_touch      termination: a body part other than the soles and the hands touched the floor
  switch_hold_end  termination: the held switch handed the robot to the backup policy for good

Optional terms, not used by the released tracker: `gated` scales the tracking rewards with exp(-max(h, 0) / h_scale),
`handed` with 1 - w. `backup_contact`, `backup_rest` and `backup_catch` pay for the three-point stance in proportion to w, and
`backup_guide` pays for acting like the backup policy.
"""
import csv

import torch

from safe_recovery.safety_map.features import JOINTS
from safe_recovery.safety_map.floor_gap import SHAPES, FloorGap

FLOOR_SHIFT = 0.00530018 - 0.00387     # m: the map's heights are the simulator's raised by this (safety_map/floor_gap.py)
BLEND_FROM = -0.05                     # h where the hand-over to the backup policy starts; it is complete at h = 0
STANCE_NEAR = 0.01                     # m: a sole or hand ball this close to the floor counts as on it
STANCE_SCALE = 0.05                    # m: how fast the contact reward falls off above that


def _rot(q):
  """(..., 4) unit quaternions w, x, y, z -> (..., 3, 3) rotation matrices."""
  w, x, y, z = q.unbind(-1)
  return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


class MapInSim:
  """h for every robot of an mjlab environment, from the robot entity's data."""

  def __init__(self, env, map_path, robot="robot"):
    self.env = env
    self.ent = env.scene[robot]
    names = [n.removesuffix("_joint") for n in self.ent.joint_names]
    self.jidx = torch.tensor([names.index(j) for j in JOINTS], device=env.device)
    self.map = torch.jit.load(map_path, map_location=env.device).eval()
    self.floor = FloorGap(self.ent.body_names, env.device) if int(self.map.P.shape[0]) == 35 else None
    self._step, self._h, self._f = None, None, None

  def features(self):
    d = self.ent.data
    bids = d.indexing.body_ids
    m = d.model.body_mass[:, bids].float()                               # (1 or n, bodies)
    inertia = d.model.body_inertia[:, bids].float()                      # principal inertias in each body's inertial frame
    com, vel = d.body_com_pose_w, d.body_com_vel_w                       # (n, bodies, 7), (n, bodies, 6), world
    M = m.sum(-1, keepdim=True)
    c = (m.unsqueeze(-1) * com[..., :3]).sum(1) / M
    v = (m.unsqueeze(-1) * vel[..., :3]).sum(1) / M
    Ri = _rot(com[..., 3:7])
    spin = Ri @ (inertia.unsqueeze(-1) * (Ri.transpose(-1, -2) @ vel[..., 3:6].unsqueeze(-1)))
    L = (m.unsqueeze(-1) * torch.cross(com[..., :3] - c.unsqueeze(1), vel[..., :3] - v.unsqueeze(1), dim=-1)).sum(1) + spin.squeeze(-1).sum(1)
    root = d.root_link_pose_w
    Rt = _rot(root[:, 3:7]).transpose(-1, -2)
    g = -Rt[..., 2]
    lin = (Rt @ v.unsqueeze(-1)).squeeze(-1)
    ang = (Rt @ (L / M).unsqueeze(-1)).squeeze(-1)
    h = root[:, 2:3] + FLOOR_SHIFT
    f = torch.cat([g, lin, ang, h, d.joint_pos[:, self.jidx]], dim=-1)
    if self.floor is not None:
      f = torch.cat([f, self.floor.of_entity(self.ent)], dim=-1)
    return f

  def h(self):
    step = self.env.common_step_counter
    if self._step != step or self._h is None:
      with torch.no_grad():
        self._f = self.features()
        self._h = self.map(self._f)
      self._step = step
    return self._h

  def gaps(self):
    """(n, 2): the floor gaps of this step's features (the rule's and the mirrored rule's)."""
    assert self.floor is not None, "this map has no floor input"
    self.h()
    return self._f[:, -2:]


def _map(env, map_path):
  if getattr(env, "_srf_map", None) is None:
    env._srf_map = MapInSim(env, map_path)
  return env._srf_map


class StanceParts:
  """The three-point stance's points: the lowest point above the hard floor of each foot's sole (its seven spheres)
  and of each hand's ball, from the bodies' poses and the collision shapes in robot/shapes_ball.csv."""

  PARTS = ("left sole", "right sole", "left ball", "right ball")

  def __init__(self, body_names, device="cpu", shapes=SHAPES):
    def part(r):
      if r["group"] == "foot":
        return 0 if r["name"].startswith("left") else 1
      return {"left_hand_ball": 2, "right_hand_ball": 3}.get(r["name"], -1)
    rows = [r for r in csv.DictReader(open(shapes)) if part(r) >= 0]
    names = [n.split("/")[-1] for n in body_names]
    links = sorted({r["link"] for r in rows})
    self.body_idx = torch.tensor([names.index(l) for l in links], device=device)
    self.link_of = torch.tensor([links.index(r["link"]) for r in rows], device=device)
    self.ends = torch.tensor([[[float(r["ax"]), float(r["ay"]), float(r["az"])], [float(r["bx"]), float(r["by"]), float(r["bz"])]] for r in rows],
                             dtype=torch.float32, device=device)
    self.radius = torch.tensor([float(r["radius"]) for r in rows], dtype=torch.float32, device=device)
    self.part = torch.tensor([part(r) for r in rows], device=device)
    assert all(int((self.part == k).sum()) > 0 for k in range(4)), "a stance point has no shape"

  def heights(self, ent):
    """(n, 4): left sole, right sole, left ball, right ball, each its lowest point above the hard floor, m."""
    pose = ent.data.body_link_pose_w
    p = pose[:, self.body_idx][:, self.link_of, :3]
    Rz = _rot(pose[:, self.body_idx][:, self.link_of, 3:7])[..., 2, :]
    z = p[..., 2:3] + torch.einsum("nsk,sek->nse", Rz, self.ends)
    low = z.min(-1).values - self.radius                                    # (n, shapes)
    inf = torch.full_like(low, float("inf"))
    return torch.stack([torch.where(self.part == k, low, inf).min(-1).values for k in range(4)], -1)


def blend(env, map_path):
  """w: 0 below h = BLEND_FROM, smoothstep to 1 at h = 0, 1 above, following h without memory. With the run-time switch
  in the training loop (switch.py, switch_in_the_loop), the w the motors got in this step instead, latch included."""
  sw = getattr(env, "_srf_switch", None)
  if sw is not None and sw.w is not None:
    return sw.w
  x = ((_map(env, map_path).h() - BLEND_FROM) / -BLEND_FROM).clamp(0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


MARGIN_FROM = -0.045                   # h where the margin charge starts; it is full at h = 0


def margin_charge(env, map_path, motion, start=MARGIN_FROM):
  """Margin charge, used with a negative weight: on ordinary clips, a ramp from 0 at h = start to 1 at h = 0 and above, so
  the tracker learns not to trip the switch by itself. Nothing on the fall clips (fallAndGetUp*), where the command
  itself goes to the floor."""
  if getattr(env, "_srf_fall_clip", None) is None:
    import numpy as np
    names = [str(n) for n in np.load(motion)["clip_names"]]
    env._srf_fall_clip = torch.tensor([n.startswith("fallAndGetUp") for n in names], device=env.device)
  ordinary = ~env._srf_fall_clip[env.command_manager.get_term("motion").clip_index]
  ramp = ((_map(env, map_path).h() - start) / -start).clamp(0.0, 1.0)
  return ramp * ordinary.float()


def handed(fn):
  """A tracking reward of the task, paid times 1 - w."""
  def term(env, map_path, **kw):
    return fn(env, **kw) * (1.0 - blend(env, map_path))
  term.__name__ = f"handed_{fn.__name__}"
  return term


def _stance(env):
  if getattr(env, "_srf_stance", None) is None:
    env._srf_stance = StanceParts(env.scene["robot"].body_names, env.device)
  return env._srf_stance


def stance_contact(env):
  """The mean of: left sole near the floor, right sole near the floor, either ball near the floor (each in [0, 1])."""
  hgt = _stance(env).heights(env.scene["robot"])
  c = torch.exp(-(hgt - STANCE_NEAR).clamp(min=0.0) / STANCE_SCALE)
  return (c[:, 0] + c[:, 1] + torch.maximum(c[:, 2], c[:, 3])) / 3.0


def backup_contact(env, map_path):
  return blend(env, map_path) * stance_contact(env)


def backup_rest(env, map_path):
  m = _map(env, map_path)
  m.h()
  f = m._f
  return blend(env, map_path) * torch.exp(-(f[:, 3:6] ** 2).sum(-1) / 0.25) * torch.exp(-(f[:, 6:9] ** 2).sum(-1) / 0.04)


def backup_catch(fn):
  """The task's action-rate penalty, times w. With the task's own weight, the penalty doubles at w = 1."""
  def term(env, map_path, **kw):
    return fn(env, **kw) * blend(env, map_path)
  term.__name__ = f"backup_{fn.__name__}"
  return term


class FrozenActor:
  """The backup policy's actor, read from an rsl_rl checkpoint and frozen: the input normalizer (x - mean) / (std + 0.01),
  the MLP with ELU between layers, and the mean action without exploration noise. Its inputs are the "guide"
  observation group (switch.py, add_guide_obs): the backup policy's own inputs, noise-free."""

  EPS = 1e-2                                   # rsl_rl's EmpiricalNormalization default

  def __init__(self, checkpoint, device):
    sd = torch.load(checkpoint, map_location=device, weights_only=False)["actor_state_dict"]
    self.mean, self.std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    self.layers = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in layers]
    self.n_in = self.layers[0][0].shape[1]

  @torch.no_grad()
  def __call__(self, x):
    assert x.shape[-1] == self.n_in, f"the guide inputs have {x.shape[-1]} columns, the frozen actor reads {self.n_in}"
    x = (x - self.mean) / (self.std + self.EPS)
    for i, (w, b) in enumerate(self.layers):
      x = x @ w.T + b
      if i < len(self.layers) - 1:
        x = torch.nn.functional.elu(x)
    return x


def _guide_error(env, checkpoint):
  """Per robot: the mean over joints of (this step's action - the frozen actor's action at the same state)^2, or None
  before the first observations. env.obs_buf holds the inputs the policy acted on (computed after the last step's
  resets), so both actions answer the same state."""
  obs = env.obs_buf.get("guide") if isinstance(env.obs_buf, dict) else None
  if obs is None:
    return None
  if getattr(env, "_srf_guide", None) is None:
    env._srf_guide = FrozenActor(checkpoint, env.device)
  ref = env._srf_guide(obs)
  return ((env.action_manager.action - ref) ** 2).mean(-1)


def backup_guide(env, map_path, checkpoint, sigma2):
  """Guidance toward the frozen backup policy: w * exp(-mean squared action difference / sigma2)."""
  err = _guide_error(env, checkpoint)
  if err is None:
    return torch.zeros(env.num_envs, device=env.device)
  return blend(env, map_path) * torch.exp(-err / sigma2)


def metric_guide_error(env, map_path, checkpoint):
  err = _guide_error(env, checkpoint)
  return torch.zeros(env.num_envs, device=env.device) if err is None else err


def backup_obs_h(env, map_path):
  return _map(env, map_path).h().clamp(-1.0, 10.0).unsqueeze(-1)


def backup_obs_w(env, map_path):
  return blend(env, map_path).unsqueeze(-1)


def metric_w(env, map_path):
  return blend(env, map_path)


def metric_contact(env, map_path):
  return stance_contact(env)


def gate(env, map_path, h_scale=0.5):
  return torch.exp(-_map(env, map_path).h().clamp(min=0.0) / h_scale)


def gated(fn):
  """A tracking reward of the task, paid times exp(-max(h, 0) / h_scale)."""
  def term(env, map_path, h_scale=0.5, **kw):
    return fn(env, **kw) * gate(env, map_path, h_scale)
  term.__name__ = f"gated_{fn.__name__}"
  return term


class BarrierValue:
  def __init__(self, cfg, env):
    self.env = env

  def reset(self, env_ids=None):
    pass

  def __call__(self, env, map_path, h_scale=0.5):
    h = _map(env, map_path).h()
    return torch.exp(-h.clamp(min=0.0) / h_scale)


class BarrierDecay:
  def __init__(self, cfg, env):
    self.before = torch.full((env.num_envs,), float("nan"), device=env.device)

  def reset(self, env_ids=None):
    if env_ids is None:
      self.before[:] = float("nan")
    else:
      self.before[env_ids] = float("nan")

  def __call__(self, env, map_path, gamma=0.05, d_max=0.05):
    h = _map(env, map_path).h()
    gap = torch.relu(h - (1.0 - gamma) * self.before)
    gap = torch.where(torch.isnan(gap), torch.zeros_like(h), gap)
    self.before = h.clone()
    env._srf_gap = gap
    return (gap / d_max).clamp(max=1.0)


def switch_hold_end(env, map_path):
  """Termination where the held switch takes over for good (train.py --driver-pay): h at the blend end or above at the
  state this step reached, or a switch that was already latched when the step began. From then on the tracker's
  actions no longer reach the motors and it earns nothing, so ending the episode gives the exact return."""
  sw = getattr(env, "_srf_switch", None)
  if sw is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  end = _map(env, map_path).h() >= sw.hi
  return end | sw.latched if sw.latched is not None else end


def floor_touch(env, map_path):
  """Termination where a forbidden part is on the floor: both floor gaps <= 0, the same test the safety map uses."""
  return _map(env, map_path).gaps().max(-1).values <= 0


# Metrics (mjlab's metrics manager: per-step values averaged over each episode, logged as Metrics/<name>). mjlab clears
# the step log whenever a robot resets, so the barrier's numbers are logged through this manager.
def metric_h(env, map_path):
  return _map(env, map_path).h().clamp(-1.0, 10.0)


def metric_outside(env, map_path):
  return (_map(env, map_path).h() > 0).float()


def metric_decay_broken(env, map_path):
  gap = getattr(env, "_srf_gap", None)
  return torch.zeros(env.num_envs, device=env.device) if gap is None else (gap > 0).float()


def metric_decay_broken_inside(env, map_path):
  gap = getattr(env, "_srf_gap", None)
  if gap is None:
    return torch.zeros(env.num_envs, device=env.device)
  return ((gap > 0) & (_map(env, map_path).h() <= 0)).float()
