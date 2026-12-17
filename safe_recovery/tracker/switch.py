"""The run-time switch between the tracker and the backup policy (a backup-barrier filter).

At every step the motors get (1 - w) * tracker action + w * backup action. The weight w comes from the safety value h of the
state both policies act on: 0 below the blend start, a smoothstep in between, 1 at the blend end (h = 0). The backup policy
reads its own inputs (the "guide" observation group), which include the last action sent to the motors.

Modes:
  no latch   w follows h up and down
  hold       once w reaches 1 it stays 1 until the operator resets the robot or the episode restarts (the released setting)
  latch      once w reaches 1 the backup keeps the robot until it has held the three-point stance for 1 s (both soles and a
             hand ball within 1 cm of the floor, centre of mass below 0.2 m/s) and the commanded torso is 0.6 m or higher

Controller spec, understood by the scripts in safe_recovery/evaluation:

    switch:<tracker.pt>+<backup.pt>[@<blend start>[:<blend end>]][!latch|!hold][~<supervised h>.pt[@<bias>]]

The default blend runs from -0.025 to 0. With "~", h comes from the sensor-only network of student/supervised_h.py plus a
bias, instead of the safety map. The released teacher is `switch:<tracker.pt>+<backup.pt>@-0.03:0!hold`.
"""
HOLD_STEPS = 50                                # 1 s of 0.02 s steps
STILL = 0.2                                    # m/s
CMD_UPRIGHT = 0.6                              # m: the command's torso height
PREFIX = "switch:"


def parse(spec):
  """(tracker checkpoint, backup checkpoint, (blend start, blend end, mode[, (supervised h, bias)])), or None for a plain
  checkpoint. The mode is False, "latch" or "hold"."""
  if not str(spec).startswith(PREFIX):
    return None
  body, lo, hi, latch, student = spec[len(PREFIX):], -0.025, 0.0, False, None
  if "~" in body:
    body, st = body.split("~", 1)
    path, _, b = st.partition("@")
    student = (path, float(b) if b else 0.0)
  for mode in ("latch", "hold"):
    if body.endswith("!" + mode):
      body, latch = body[:-len(mode) - 1], mode
  if "@" in body:
    body, b = body.rsplit("@", 1)
    lo, hi = (float(v) for v in b.split(":")) if ":" in b else (float(b), 0.0)
  tracker, backup = body.split("+")
  assert lo < hi <= 0.0
  return tracker, backup, ((lo, hi, latch) if student is None else (lo, hi, latch, student))


def label(spec):
  import os
  p = parse(spec)
  if p is None:
    return os.path.basename(os.path.dirname(os.path.abspath(spec)))
  run = lambda ck: os.path.basename(os.path.dirname(os.path.abspath(ck)))
  return f"{run(p[0])}+{run(p[1])}" + (f"+{p[2][2]}" if p[2][2] else "")


def add_guide_obs(cfg):
  """Adds the backup policy's inputs as the observation group "guide": the actor's terms without the command and anchor
  terms, then the gravity direction, without noise. The tracker does not read it; the switch passes it to the backup."""
  import copy
  from mjlab.envs.mdp.observations import projected_gravity
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  from safe_recovery.backup.stance_env import DROPPED
  terms = {k: copy.deepcopy(v) for k, v in cfg.observations["actor"].terms.items() if k not in DROPPED}
  for t in terms.values():
    t.noise = None
  terms["projected_gravity"] = ObservationTermCfg(func=projected_gravity)
  cfg.observations["guide"] = ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False)
  return cfg


class Switch:
  """switch(obs) returns the blended action; .w holds the last step's w per robot."""

  def __init__(self, base, tracker_policy, backup_checkpoint, map_path, blend):
    """blend: the blend start alone (the end is then h = 0), or (start, end[, mode[, (supervised h, bias)]])."""
    from safe_recovery.tracker.barrier import FrozenActor, MapInSim, StanceParts
    self.base = base
    self.tracker = tracker_policy
    self.frozen = FrozenActor(backup_checkpoint, base.device)
    student = blend[3] if isinstance(blend, (tuple, list)) and len(blend) > 3 else None
    if student:
      from safe_recovery.student.h_in_sim import StudentMapInSim
      self.mis = StudentMapInSim(base, map_path, *student)
    else:
      self.mis = MapInSim(base, map_path)
    if isinstance(blend, (tuple, list)):
      self.lo, self.hi = float(blend[0]), float(blend[1])
      self.latch = blend[2] if len(blend) > 2 else False
      self.latch = "latch" if self.latch is True else (self.latch or False)
      assert self.latch in (False, "latch", "hold"), self.latch
    else:
      self.lo, self.hi, self.latch = float(blend), 0.0, False
    self.sp = StanceParts(base.scene["robot"].body_names, base.device) if self.latch else None
    self.command = base.command_manager.get_term("motion") if self.latch else None
    self.latched, self.held, self._last_len = None, None, None
    self.w = None

  def weight(self):
    import torch
    from safe_recovery.tracker.barrier import STANCE_NEAR
    x = ((self.mis.h() - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0)
    w = x * x * (3.0 - 2.0 * x)
    if not self.latch:
      return w
    if self.latched is None:
      self.latched = torch.zeros_like(w, dtype=torch.bool)
      self.held = torch.zeros_like(w, dtype=torch.long)
    ln = self.base.episode_length_buf
    if self._last_len is not None:             # a robot whose episode restarted starts unlatched
      fresh = ln <= self._last_len             # the step count grows by one unless the episode restarted
      self.latched &= ~fresh
      self.held[fresh] = 0
    self._last_len = ln.clone()
    hs = self.sp.heights(self.base.scene["robot"])
    stance = (hs[:, 0] <= STANCE_NEAR) & (hs[:, 1] <= STANCE_NEAR) & (hs[:, 2:].min(-1).values <= STANCE_NEAR)
    still = self.mis._f[:, 3:6].norm(dim=-1) < STILL
    self.held = torch.where(stance & still, self.held + 1, torch.zeros_like(self.held))
    release = self.latched & (self.held >= HOLD_STEPS) & (self.command.anchor_pos_w[:, 2] >= CMD_UPRIGHT)
    if self.latch == "hold":                   # only the operator resets the robot
      release = torch.zeros_like(release)
    self.latched = (self.latched & ~release) | (w >= 1.0)
    return torch.where(self.latched, torch.ones_like(w), w)

  def blend(self, a, guide_obs):
    w = self.weight()
    self.w = w.clone()
    w = w.unsqueeze(-1)
    return (1.0 - w) * a + w * self.frozen(guide_obs)

  def __call__(self, obs):
    return self.blend(self.tracker(obs), obs["guide"])


def switch_in_the_loop(env, backup_checkpoint, map_path, blend, driver_pay=False):
  """Puts the switch into training (train.py --switch): the environment's step sends the blended action to the motors, while
  PPO updates on the tracker's own action, so to the tracker the switch is part of the world. The blend uses the state
  the action answers, because env.obs_buf holds the inputs computed after the last step's resets. The switch is kept
  on the environment (_srf_switch), so barrier.blend sees the w the motors got.
  driver_pay multiplies each step's whole reward by 1 - w, so the tracker is paid only for the share of the step it
  drove. The logged reward terms stay unweighted."""
  base = env.unwrapped
  sw = Switch(base, None, backup_checkpoint, map_path, blend)
  base._srf_switch = sw
  inner = env.step

  def step(actions):
    out = inner(sw.blend(actions, base.obs_buf["guide"]))
    if not driver_pay:
      return out
    obs, rew, dones, extras = out
    return obs, rew * (1.0 - sw.w), dones, extras

  env.step = step
  return sw
