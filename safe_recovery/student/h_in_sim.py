"""Runs the switch on the sensor-only h of student/supervised_h.py instead of the safety map's h, in closed loop.

StudentMapInSim takes the place of tracker/barrier.py's MapInSim. Each step it reads the last K ticks of the robot's own
sensors with the noise the network was trained with: uniform per tick, plus a fixed encoder offset per robot and joint.
The network's h plus a constant `bias` gives the blend weight and the latch. A positive bias makes the hand-over come
earlier. The safety map still runs every step, but its h (h_map) is only for the record.

Used through a switch spec (tracker/switch.py), with the network after "~":

    switch:<tracker.pt>+<backup.pt>@-0.03:0!hold~<h_k5.pt>[@<bias>]
"""
import numpy as np
import torch

from safe_recovery.tracker.barrier import MapInSim
from safe_recovery.student.supervised_h import BIAS, NOISE, Net


class StudentMapInSim(MapInSim):
  """MapInSim whose h() is the sensor-only network's. student: a windowed network saved by supervised_h.py."""

  def __init__(self, env, map_path, student, bias=0.0, noise=True, seed=0):
    super().__init__(env, map_path)
    ck = torch.load(student, map_location=env.device, weights_only=False)
    assert ck["k"] > 0 and not ck.get("acc", False) and not ck.get("gru", False), "only the windowed network without the accelerometer can run here"
    om = env.observation_manager
    names = list(om.active_terms["guide"])
    dims = [int(np.prod(d)) for d in om.group_obs_term_dim["guide"]]
    at = np.cumsum([0] + dims)
    terms = list(ck["terms"])
    self.cols = torch.as_tensor(np.concatenate([np.arange(at[names.index(t)], at[names.index(t) + 1]) for t in terms]), device=env.device)
    self.width = torch.as_tensor(np.concatenate([np.full(dims[names.index(t)], NOISE[t]) for t in terms]), dtype=torch.float32, device=env.device)
    self.jp = torch.as_tensor(np.concatenate([np.full(dims[names.index(t)], t == "joint_pos") for t in terms]), dtype=torch.float32, device=env.device)
    self.k = int(ck["k"])
    self.net = Net(len(self.cols), self.k).to(env.device)
    self.net.load_state_dict(ck["state"])
    self.net.eval()
    self.mu, self.sd = ck["mu"].to(env.device), ck["sd"].to(env.device)
    self.bias, self.noise = float(bias), bool(noise)
    self.gen = torch.Generator(device=env.device).manual_seed(seed)
    self.buf, self.enc, self._len = None, None, None
    self._sstep, self._hs, self.h_map = None, None, None

  def _offsets(self, n):
    return (torch.rand(n, len(self.cols), device=self.env.device, generator=self.gen) * 2 - 1) * BIAS * self.jp

  def h(self):
    step = self.env.common_step_counter
    if self._sstep == step and self._hs is not None:
      return self._hs
    with torch.no_grad():
      self.h_map = super().h()                                 # the safety map's h, for the record
      x = self.env.obs_buf["guide"][:, self.cols].float()
      n = x.shape[0]
      if self.enc is None:
        self.enc = self._offsets(n) if self.noise else torch.zeros_like(x)
      ln = self.env.episode_length_buf
      fresh = torch.ones(n, dtype=torch.bool, device=x.device) if self._len is None else ln <= self._len
      self._len = ln.clone()
      if self.noise:                                           # a restarted robot draws a new encoder offset
        self.enc = torch.where(fresh.unsqueeze(-1), self._offsets(n), self.enc)
        x = x + (torch.rand(x.shape, device=x.device, generator=self.gen) * 2 - 1) * self.width + self.enc
      z = ((x - self.mu) / self.sd).unsqueeze(1)
      if self.buf is None:
        self.buf = z.expand(-1, self.k, -1).clone()
      else:                                                    # a restarted robot fills it with its first reading
        self.buf = torch.where(fresh.view(-1, 1, 1), z.expand(-1, self.k, -1), torch.cat([self.buf[:, 1:], z], 1))
      self._hs = self.net(self.buf) + self.bias
    self._sstep = step
    return self._hs
