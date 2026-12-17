"""The student: one sensor-only network that replaces the teacher (tracker, safety map and backup policy).

Input, every 20 ms tick: 127 numbers from the operator's command and the robot's own sensors (the "student" observation
group, add_student_obs): the command (46), the reference orientation seen from the torso (6), the gyro (3), the joint
angles (23) and speeds (23), the last action (23) and the gravity direction (3). It gets no pelvis height and no world
velocity. The network reads the last K = 5 ticks (0.1 s) of them, plus the latch bit.
Output: the 23 joint actions and the student's own safety value h (h < 0 is safe).

In simulation the readings carry uniform noise drawn every tick (NOISE) and a fixed encoder offset per robot and joint
(ENCODER). See Sensors.

The latch bit lives outside the network. It is 0 until h reaches the latch line on `ticks` ticks in a row, then 1 until
the operator resets the robot. On the tick where it flips, the action is taken again with the bit at 1. The student
copies the teacher's blended action while the bit is 0 and the backup policy's action once it is 1. Training uses
line 0 and 1 tick. Both are run-time settings.

Controller spec, understood by the scripts in safe_recovery/evaluation:

    student:<student.pt>[@<latch h>[:<ticks>]]

The released setting is `student:<student.pt>@0.0:1`. In code the prefix is left out:

    policy = Student(base, "<student.pt>@0.0:1")
    action = policy(obs)                         # obs: the environment's observations, with the "student" group
    policy.h, policy.latched, policy.w           # w: the smoothstep of h from the blend start, 1 once latched
"""
import numpy as np
import torch
import torch.nn as nn

K = 5
NOISE = dict(motion_anchor_ori_b=0.05, base_ang_vel=0.2, joint_pos=0.01, joint_vel=0.5, projected_gravity=0.05)
ENCODER = 0.01
H_CLIP = 0.25
H_SCALE = 10.0                                 # the network's raw output for h is h times this (h has a small range)
HIDDEN = (512, 512, 256)
PREFIX = "student:"
LATCH_H = 0.0                                  # the latch bit flips once h >= LATCH_H
LATCH_TICKS = 1                                # on this many ticks in a row


def add_student_obs(cfg):
  """Adds the "student" observation group: the tracker's terms ("actor") without noise, then the gravity direction.
  Sensors adds the noise instead, so training and evaluation noise the readings in the same way."""
  import copy
  from mjlab.envs.mdp.observations import projected_gravity
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  terms = {k: copy.deepcopy(v) for k, v in cfg.observations["actor"].terms.items()}
  for t in terms.values():
    t.noise = None
  terms["projected_gravity"] = ObservationTermCfg(func=projected_gravity)
  cfg.observations["student"] = ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False)
  return cfg


def layout(base):
  """(term names, term sizes, noise half-width per column, mask of the joint-angle columns) of the "student" group."""
  om = base.observation_manager
  names = list(om.active_terms["student"])
  dims = [int(np.prod(d)) for d in om.group_obs_term_dim["student"]]
  width = np.concatenate([np.full(d, NOISE.get(t, 0.0)) for t, d in zip(names, dims)]).astype(np.float32)
  jp = np.concatenate([np.full(d, t == "joint_pos") for t, d in zip(names, dims)]).astype(np.float32)
  return names, dims, width, jp


class StudentNet(nn.Module):
  """forward(window, bit) returns (action (b, 23), h (b,)). window (b, K, n_obs): raw readings, oldest first; bit (b,):
  the latch bit. The input scaling (mu, sd) is part of the network."""
  k: int
  n_obs: int
  n_act: int
  h_scale: float

  def __init__(self, n_obs, k=K, n_act=23, hidden=HIDDEN):
    super().__init__()
    self.k, self.n_obs, self.n_act, self.h_scale = int(k), int(n_obs), int(n_act), float(H_SCALE)
    self.register_buffer("mu", torch.zeros(n_obs))
    self.register_buffer("sd", torch.ones(n_obs))
    layers, n = [], n_obs * k + 1
    for h in hidden:
      layers += [nn.Linear(n, h), nn.ELU()]
      n = h
    layers.append(nn.Linear(n, n_act + 1))
    self.f = nn.Sequential(*layers)

  def forward(self, win, bit):
    z = ((win - self.mu) / self.sd).flatten(1)
    y = self.f(torch.cat([z, bit.to(z.dtype).unsqueeze(-1)], -1))
    return y[:, :self.n_act], y[:, self.n_act] / self.h_scale


def act_latch(net, win, bit, run=None, thr=LATCH_H, ticks=LATCH_TICKS):
  """One tick with the latch rule; returns (action, h, new bit, run). run counts the ticks in a row with h >= thr. The
  bit flips where run reaches ticks, and there the action is taken again with the bit at 1."""
  a0, h = net(win, bit)
  over = h >= thr
  run = over.to(torch.int32) if run is None else torch.where(over, run + 1, torch.zeros_like(run))
  nb = bit | (run >= ticks)
  if bool((nb & ~bit).any()):
    a1, _ = net(win, nb)
    a0 = torch.where((nb & ~bit).unsqueeze(-1), a1, a0)
  return a0, h, nb, run


def act(net, win, bit):
  """act_latch as used in training: the bit flips at once where h >= 0. Returns (action, h, new bit)."""
  return act_latch(net, win, bit)[:3]


class Sensors:
  """The window of noisy readings for every robot. A robot whose episode restarted (fresh) fills its window with its
  first reading and gets a new encoder offset."""

  def __init__(self, base, k=K, noise=True, seed=0):
    names, dims, width, jp = layout(base)
    self.names, self.dims = names, dims
    dev = base.device
    self.width = torch.as_tensor(width, device=dev)
    self.jp = torch.as_tensor(jp, device=dev)
    self.k, self.noise = k, noise
    self.gen = torch.Generator(device=dev).manual_seed(seed)
    self.buf, self.enc = None, None

  def _enc(self, n):
    return (torch.rand(n, len(self.jp), device=self.jp.device, generator=self.gen) * 2 - 1) * ENCODER * self.jp

  def __call__(self, x, fresh):
    """x (n, n_obs): clean readings; fresh (n,): bool. Returns the window (n, K, n_obs), oldest first."""
    x = x.float()
    if self.noise:
      self.enc = self._enc(x.shape[0]) if self.enc is None else torch.where(fresh.unsqueeze(-1), self._enc(x.shape[0]), self.enc)
      x = x + (torch.rand(x.shape, device=x.device, generator=self.gen) * 2 - 1) * self.width + self.enc
    x = x.unsqueeze(1)
    if self.buf is None:
      self.buf = x.expand(-1, self.k, -1).clone()
    else:
      self.buf = torch.where(fresh.view(-1, 1, 1), x.expand(-1, self.k, -1), torch.cat([self.buf[:, 1:], x], 1))
    return self.buf


def load(path, device):
  """Returns (the network, the checkpoint) of a file saved by student/train.py."""
  ck = torch.load(path, map_location=device, weights_only=False)
  net = StudentNet(ck["n_obs"], ck["k"], ck["n_act"], tuple(ck["hidden"])).to(device)
  net.load_state_dict(ck["state"])
  return net.eval(), ck


class Student:
  """The student as a controller for the evaluation scripts: policy(obs) returns the actions; .h, .latched and .w hold
  the last tick's values per robot. path: "<student.pt>[@<latch h>[:<ticks>]]"."""

  def __init__(self, base, path, noise=True, seed=0):
    self.base = base
    path, self.thr, self.ticks = parse_spec(path)
    self.net, ck = load(path, base.device)
    self.sense = Sensors(base, ck["k"], noise, seed)
    assert self.sense.names == list(ck["terms"]), f"the observation terms {self.sense.names} differ from the checkpoint's {list(ck['terms'])}"
    self.lo = float(ck["blend"])
    self.bit, self.run, self._len = None, None, None
    self.w = self.latched = self.h = None

  @torch.no_grad()
  def __call__(self, obs):
    ln = self.base.episode_length_buf
    n = ln.shape[0]
    fresh = torch.ones(n, dtype=torch.bool, device=ln.device) if self._len is None else ln <= self._len
    self._len = ln.clone()
    win = self.sense(obs["student"], fresh)
    self.bit = torch.zeros(n, dtype=torch.bool, device=ln.device) if self.bit is None else self.bit & ~fresh
    self.run = torch.zeros(n, dtype=torch.int32, device=ln.device) if self.run is None else torch.where(fresh, 0, self.run)
    a, h, self.bit, self.run = act_latch(self.net, win, self.bit, self.run, self.thr, self.ticks)
    x = ((h - self.lo) / (0.0 - self.lo)).clamp(0.0, 1.0)
    self.h = h
    self.w = torch.where(self.bit, torch.ones_like(h), x * x * (3.0 - 2.0 * x))
    self.latched = self.bit.clone()
    return a


def parse_spec(path):
  """Splits "<student.pt>[@<latch h>[:<ticks in a row>]]" into (path, latch h, ticks). The defaults are 0 and 1."""
  path, thr, ticks = str(path), LATCH_H, LATCH_TICKS
  if "@" in path:
    path, rest = path.rsplit("@", 1)
    thr, _, n = rest.partition(":")
    thr, ticks = float(thr), int(n) if n else LATCH_TICKS
  assert ticks >= 1
  return path, thr, ticks


def student_path(spec):
  """What follows "student:" in a controller spec, or None if the spec is not a student."""
  s = str(spec)
  return s[len(PREFIX):] if s.startswith(PREFIX) else None
