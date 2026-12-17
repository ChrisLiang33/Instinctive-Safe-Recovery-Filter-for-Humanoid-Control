"""The final training environment of the backup policy: plan_starts.py plus wide starts, randomisation and charges.

Starts. Each restart draws one kind (SHARES, or the shares given to backup_env_cfg):
  plan  a state the planner solved, with the joint-angle hint (plan_starts.py)
  tip   a standing robot turned rigidly about the edge of its soles by 3 to 50 degrees, in any direction, and moving as
        if it had tipped over from rest (tip_starts.py), its spin scaled by 0.7 to 1.3
  kick  a clip moment off the floor, its velocity changed by 0.3 to 2.0 m/s in any horizontal direction and its roll and
        pitch spin by up to 0.5 rad/s
  low   a clip moment off the floor with the pelvis below 0.55 m, half of them with a kick of up to 1.0 m/s
  clip  a clip moment off the floor, unchanged
  hand  a state where the run-time switch handed a pushed, walking robot over to the backup (handover_starts.py)

Randomisation. Drawn at each restart: a loop delay of 0 to 30 ms, the friction of the soles and balls (0.40 to 1.0),
every link's mass and inertia (scaled by 0.9 to 1.1) and centre of mass (shifted by up to 1 cm, or 5 cm for the torso).
All through a run: pushes on the torso of up to 30 N per axis for 0.05 to 0.2 s, every 1 to 4 s. The tracking task's
joint encoder bias stays.

Inputs. The actor reads the 75 inputs of stance_env.py, without the delay or the friction. The critic also reads both.

Reward. The comment block above WEIGHTS lists every term with its formula and weight.

Mirror. Left and right can be treated alike in three ways, chosen in train.py: mirrored copies of the plan and hand
starts, mirrored training samples, and a mirror loss on the actor.
"""
import math
import os
import re
from dataclasses import dataclass, fields

import numpy as np
import torch

from safe_recovery.tracker.barrier import STANCE_NEAR, _rot, _stance

MAX_LAG = 6                      # physics steps of 5 ms: a loop delay of 0 to 30 ms
GRIP = (0.40, 1.0)               # sliding friction of the soles and balls
MASS = (0.9, 1.1)                # every link's mass (and inertia) scale
COM_SHIFT = 0.01                 # m: every link's centre of mass, each axis
TORSO_SHIFT = 0.05               # m: the torso's
NUDGE_N, NUDGE_NM = 30.0, 3.0    # the light pushes on the torso: N and N m on each axis
NUDGE_S, NUDGE_EVERY = (0.05, 0.2), (1.0, 4.0)    # s: how long a push lasts, the time between pushes
KICK = (0.3, 2.0)                # m/s: the kick starts' push
LOW_KICK = 1.0                   # m/s: the largest push of a low start
KICK_SPIN = 0.5                  # rad/s: roll and pitch spin added to a kick
LOW_Z = 0.55                     # m: a low start's pelvis
TIP_SPIN = (0.7, 1.3)            # the tip starts' spin scale
SHARES = dict(plan=0.25, tip=0.25, kick=0.20, low=0.10, clip=0.20, hand=0.0)
BRAKE_TOP = 0.20                 # m: height where the hand balls' braking curve starts
BRAKE_V0, BRAKE_A = 1.5, 15.0    # m/s allowed at the floor, m/s^2 of braking: allowed speed sqrt(V0^2 + 2 A height)
KINDS = ("plan", "tip", "kick", "low", "clip", "hand")
EARLY = (0.4, 0.5)               # early_relief's defaults: for the first 0.4 s of a run, charges at half
TORQUE_FROM = 0.7                # share of a motor's peak where the torque charge starts
IMPACT_NEAR = 0.06               # m: a sole or ball this close to the floor and moving down is coming down onto it
PLANTED = 0.003                  # m: a sole or ball this low is planted (as in evaluation/conditions.py)

# The full reward. mjlab multiplies every term by its weight and by the 20 ms step. P in [0, 1] is the stance pay, the
# product over the left sole, the right sole and the better ball (stance_env.py, full_stance).
#   stance_rest      +2.5    P exp(-|v|^2 / 0.25) exp(-|L/m|^2 / 0.04): v the centre of mass velocity, L/m the angular
#                            momentum about it per unit mass
#   plan_hint        +1.0    exp(-mean squared joint error / 0.8^2) against the plan, plan starts only, for 1.6 s
#   action_rate_l2   -0.2    sum over joints of the squared change of the action since the last step (*)
#   joint_vel        -0.002  sum over joints of the squared joint speed (*)
#   joint_limit      -10     mjlab's term: overshoot past 90% of each joint's range
#   self_collisions  -10     mjlab's term: contacts between the robot's own links
#   torque_peak      -10     sum over motors of max(|torque| / peak - 0.7, 0)^2
#   impact           -2      sum over soles and balls of the squared downward speed while within 6 cm of the floor
#   hold_drift       -2      P times the sum of the sideways speeds of the planted points
# Options of backup_env_cfg, with the values used for the final policy:
#   hand_brake       -5      sum over the balls of max(downward speed - sqrt(v0^2 + 2 a height), 0)^2 while within 20 cm
#                            of the floor, v0 = 2.0 m/s, a = 15 m/s^2
#   touch_charge     -12     charged once, on the step a run ends on a forbidden contact
#   early            0.4 s, 0.5: the terms marked (*) count half in the first 0.4 s of a run, to leave room for a fast
#                            reach with a hand or foot
WEIGHTS = dict(joint_vel=-2e-3, torque_peak=-10.0, impact=-2.0, hold_drift=-2.0)
GRIP_GEOMS = r"^((left|right)_foot[1-7]|(left|right)_hand_ball)_collision$"


# ---- the loop delay ---------------------------------------------------------------------------------------------

def handover_slots(base, max_lag=MAX_LAG, joints=23):
  """Creates the per-robot slots that a hand start fills: the joint targets still in the delay queue (max_lag + 1,
  oldest first) and the delay to start with. add_random_latency takes them at the first control step after a restart."""
  n = base.num_envs
  if getattr(base, "_srf_bl_pending", None) is None:
    base._srf_backlog = torch.zeros(n, max_lag + 1, joints, device=base.device)
    base._srf_bl_pending = torch.zeros(n, dtype=torch.bool, device=base.device)
    base._srf_bl_active = torch.zeros(n, dtype=torch.bool, device=base.device)
    base._srf_lag_next = torch.full((n,), -1, dtype=torch.long, device=base.device)


def add_random_latency(base, max_lag=MAX_LAG):
  """Delays every action term: joint targets reach the motors base._srf_lag[robot] physics steps (5 ms each) after the
  controller sent them. It is evaluation/conditions.py's add_latency with a delay per robot, which resample_lag draws at
  each restart. A restarted robot has no backlog, unless a hand start left one (handover_slots): then its first control
  step takes that backlog and that delay. The queue is kept as base._srf_queue (max_lag + 1, robots, joints; newest
  last), which handover_starts.py reads."""
  n = base.num_envs
  if getattr(base, "_srf_lag", None) is None:
    base._srf_lag = torch.zeros(n, dtype=torch.long, device=base.device)
  handover_slots(base, max_lag)
  ar = torch.arange(n, device=base.device)
  for term in base.action_manager._terms.values():
    inner = term.apply_actions
    queue = {}

    def apply(inner=inner, term=term, queue=queue):
      p = term._processed_actions
      if "q" not in queue:
        queue["q"] = p.unsqueeze(0).repeat(max_lag + 1, 1, 1)
      else:
        queue["q"] = torch.cat([queue["q"][1:], p.unsqueeze(0)])
      fresh = base.episode_length_buf == 0
      use = base._srf_bl_pending & fresh
      if bool(use.any()):                          # a hand start: the targets still in the delay, then this one
        bl = torch.cat([base._srf_backlog[:, 1:], p.unsqueeze(1)], 1).transpose(0, 1)
        queue["q"] = torch.where(use.view(1, -1, 1), bl, queue["q"])
        base._srf_lag[:] = torch.where(use & (base._srf_lag_next >= 0), base._srf_lag_next, base._srf_lag)
        base._srf_bl_active |= use
        base._srf_bl_pending &= ~use
        base._srf_lag_next[use] = -1
      fill = fresh & ~base._srf_bl_active
      queue["q"] = torch.where(fill.view(1, -1, 1), p.unsqueeze(0), queue["q"])
      base._srf_bl_active &= fresh
      base._srf_queue = queue["q"]
      sent = term._processed_actions
      term._processed_actions = queue["q"][max_lag - base._srf_lag, ar]
      try:
        inner()
      finally:
        term._processed_actions = sent
    term.apply_actions = apply
  return max_lag


def resample_lag(env, env_ids, max_lag=MAX_LAG):
  """Draws a loop delay of 0 to max_lag physics steps for each restarted robot."""
  if getattr(env, "_srf_lag", None) is None:
    env._srf_lag = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env._srf_lag[env_ids] = torch.randint(0, max_lag + 1, (len(env_ids),), device=env.device)


def obs_lag(env):
  """(n, 1): the loop delay as a share of MAX_LAG."""
  lag = getattr(env, "_srf_lag", None)
  if lag is None:
    return torch.zeros(env.num_envs, 1, device=env.device)
  return (lag.float() / MAX_LAG).unsqueeze(-1)


def _grip_geom(env):
  """Index of one sole or ball geom. All of them share one friction value, so one is enough to read it."""
  if getattr(env, "_srf_grip_geom", None) is None:
    import mujoco
    m = env.sim.mj_model
    ids = [g for g in range(m.ngeom) if re.fullmatch(GRIP_GEOMS, (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").split("/")[-1])]
    assert len(ids) == 16, f"expected 14 sole spheres and 2 balls, found {len(ids)}"
    env._srf_grip_geom = ids[0]
  return env._srf_grip_geom


def obs_grip(env):
  """(n, 1): the sliding friction of the soles and balls."""
  fr = env.sim.model.geom_friction
  return fr[:, _grip_geom(env), 0].float().reshape(-1, 1).expand(env.num_envs, 1)


# ---- the stance parts' lowest points and speeds ------------------------------------------------------------------

def part_points(env):
  """The lowest point of the left sole, right sole, left ball and right ball: heights (n, 4), positions (n, 4, 3) and
  velocities (n, 4, 3) of the link's material point there, in the world frame."""
  sp = _stance(env)
  ent = env.scene["robot"]
  pose = ent.data.body_link_pose_w[:, sp.body_idx][:, sp.link_of]          # (n, shapes, 7)
  vel = ent.data.body_link_vel_w[:, sp.body_idx][:, sp.link_of]            # (n, shapes, 6): of the link origin, world
  R = _rot(pose[..., 3:7])
  ends = pose[..., None, :3] + torch.einsum("nsij,sej->nsei", R, sp.ends)  # (n, shapes, 2, 3)
  ends = torch.cat([ends[..., :2], ends[..., 2:] - sp.radius[None, :, None, None]], -1)
  z = ends[..., 2].flatten(1)
  part = sp.part.repeat_interleave(2)
  inf = torch.full_like(z, float("inf"))
  idx = torch.stack([torch.where(part == k, z, inf).argmin(-1) for k in range(4)], -1)          # (n, 4)
  pts = ends.flatten(1, 2).gather(1, idx.unsqueeze(-1).expand(-1, -1, 3))
  shape = (idx // 2).unsqueeze(-1).expand(-1, -1, 3)
  x, lv, av = pose[..., :3].gather(1, shape), vel[..., :3].gather(1, shape), vel[..., 3:6].gather(1, shape)
  v = lv + torch.cross(av, pts - x, dim=-1)
  return pts[..., 2], pts, v


def _peaks(env):
  """(motors,): each motor's peak torque, N m."""
  if getattr(env, "_srf_peaks", None) is None:
    from safe_recovery.robot import g1_ball
    ent = env.scene["robot"]
    peaks = []
    for name in ent.actuator_names:
      v = [a.saturation_effort for a in g1_ball.BALL_ACTUATORS if any(re.fullmatch(e, name) for e in a.target_names_expr)]
      assert len(v) == 1, f"actuator {name}: {len(v)} motor groups match"
      peaks.append(float(v[0]))
    env._srf_peaks = torch.tensor(peaks, device=env.device)
  return env._srf_peaks


def torque_share(env):
  """(n, motors): each motor's torque now as a share of its peak."""
  return env.scene["robot"].data.actuator_force.abs() / _peaks(env)


# ---- the charges -------------------------------------------------------------------------------------------------

def torque_peak(env, start=TORQUE_FROM):
  """(n,): sum over motors of the squared torque above `start`, as a share of the peak."""
  return ((torque_share(env) - start).clamp(min=0.0) ** 2).sum(-1)


def impact(env, near=IMPACT_NEAR):
  """(n,): sum over the soles and balls of the squared downward speed while within `near` of the floor."""
  h, _, v = part_points(env)
  down = (-v[..., 2]).clamp(min=0.0)
  return ((h <= near).float() * down ** 2).sum(-1)


def _planted(h):
  """(n, 4) mask of the planted points: both soles and the lower ball, each within PLANTED of the floor."""
  lower = h[:, 2] <= h[:, 3]
  use = torch.stack([torch.ones_like(lower), torch.ones_like(lower), lower, ~lower], -1)
  return (h <= PLANTED) & use


def hold_drift(env):
  """(n,): the stance pay times the sum of the planted points' sideways speeds, so that a held stance does not slide."""
  from safe_recovery.backup.stance_env import full_stance
  h, _, v = part_points(env)
  slide = v[..., :2].norm(dim=-1)
  return full_stance(env) * (_planted(h).float() * slide).sum(-1)


def hand_brake(env, top=BRAKE_TOP, v0=BRAKE_V0, acc=BRAKE_A):
  """(n,): sum over the hand balls of the squared downward speed beyond a braking curve, while within `top` of the
  floor. The allowed speed falls from sqrt(v0^2 + 2 acc top) at `top` to v0 at the floor, so the hand may come down fast
  high up and must slow before it lands. impact() alone is too late for that: a hand at 4.5 m/s crosses its last 6 cm
  within one control step."""
  h, _, v = part_points(env)
  hb, down = h[:, 2:], (-v[:, 2:, 2]).clamp(min=0.0)
  allowed = torch.sqrt(v0 * v0 + 2.0 * acc * hb.clamp(min=0.0))
  return ((hb <= top).float() * (down - allowed).clamp(min=0.0) ** 2).sum(-1)


def forbidden_touch(env):
  """(n,): 1 / dt on the step a run ends on a forbidden contact, the only ending besides the time limit. mjlab scales
  every reward by dt, so with weight -C the contact costs C once. Choose C above the whole charge of the hardest hand
  landing: then holding a hand back and ending the run is never cheaper than a hard catch."""
  return env.termination_manager.terminated.float() / env.step_dt


def ball_down(side):
  """A metric: 1 for robots whose left (side 0) or right (side 1) ball is within 2 cm of the floor."""
  def f(env):
    return (_stance(env).heights(env.scene["robot"])[:, 2 + side] <= 0.02).float()
  f.__name__ = f"ball_down_{'left' if side == 0 else 'right'}"
  return f


# ---- the mirror: left and right swapped through the body's sagittal plane ----------------------------------------

def joint_mirror(names):
  """perm, sign: the mirrored robot's joint i = sign[i] x this robot's joint perm[i]. Left and right swap, and the roll
  and yaw joints turn the other way. The same rule holds for joint angles, speeds, targets and actions, because the
  default pose and the action scale are mirror-symmetric (train.py checks this)."""
  def partner(n):
    return n.replace("left", "@").replace("right", "left").replace("@", "right")
  perm = np.array([names.index(partner(n)) for n in names])
  sign = np.array([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in names], np.float32)
  return perm, sign


def mirror_state(s, perm, sign):
  """Robot states (n, 59) mirrored through the x-z plane. The columns are the root position relative to the robot's
  origin, the quaternion (w, x, y, z), the linear and angular velocity in world axes, 23 joint angles and 23 joint
  speeds."""
  m = s.clone()
  m[:, 1] = -s[:, 1]
  m[:, 4], m[:, 6] = -s[:, 4], -s[:, 6]                   # the quaternion becomes (w, -x, y, -z)
  m[:, 8] = -s[:, 8]
  m[:, 10], m[:, 12] = -s[:, 10], -s[:, 12]               # an angular velocity is a pseudovector: (-wx, wy, -wz)
  m[:, 13:36] = s[:, 13:36][:, perm] * sign
  m[:, 36:59] = s[:, 36:59][:, perm] * sign
  return m


_SYM = {}                        # the mirror plan of each environment, by id


def _partner(n):
  return n.replace("left", "@").replace("right", "left").replace("@", "right")


def _group_mirror(om, group, jp, js, bodies):
  """(index, sign) over the numbers of one observation group: mirrored input i = sign[i] x input index[i]. Each input
  has its own rule; an input without one raises ValueError."""
  nj = len(jp)
  bp = [bodies.index(_partner(b)) for b in bodies] if bodies else []
  idx, sg, o = [], [], 0
  for term, dim in zip(om.active_terms[group], om.group_obs_term_dim[group]):
    n = int(np.prod(dim))
    if term == "base_ang_vel" and n == 3:              # a pseudovector in the body frame: (-wx, wy, -wz)
      p, sgn = [0, 1, 2], [-1.0, 1.0, -1.0]
    elif term in ("projected_gravity", "base_lin_vel") and n == 3:   # vectors in the body frame: (x, -y, z)
      p, sgn = [0, 1, 2], [1.0, -1.0, 1.0]
    elif term in ("joint_pos", "joint_vel", "actions") and n == nj:
      p, sgn = list(jp), list(js)
    elif term == "body_pos" and bodies and n == 3 * len(bodies):     # positions: the partner's, y negated
      p = [3 * bp[b] + k for b in range(len(bodies)) for k in range(3)]
      sgn = [1.0, -1.0, 1.0] * len(bodies)
    elif term == "body_ori" and bodies and n == 6 * len(bodies):
      # the first two columns of each rotation R, row by row; the mirror image is S R S with S = diag(1, -1, 1)
      p = [6 * bp[b] + k for b in range(len(bodies)) for k in range(6)]
      sgn = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0] * len(bodies)
    elif term == "stance_heights" and n == 4:          # left sole, right sole, left ball, right ball
      p, sgn = [1, 0, 3, 2], [1.0] * 4
    elif term in ("delay", "grip") and n == 1:         # the same on both sides
      p, sgn = [0], [1.0]
    else:
      raise ValueError(f"no mirror for the {group} input {term} ({n} numbers)")
    idx += [o + int(i) for i in p]
    sg += [float(x) for x in sgn]
    o += n
  return idx, sg


def _sym_plan(env):
  """The mirror rules of an environment, built once: joint order and signs, and (index, sign) per observation group."""
  base = env.unwrapped if hasattr(env, "unwrapped") else env
  if id(base) in _SYM:
    return _SYM[id(base)]
  names = list(base.scene["robot"].joint_names)
  jp, js = joint_mirror(names)
  om = base.observation_manager
  try:
    bodies = list(base.command_manager.get_term("motion").cfg.body_names)
  except Exception:
    bodies = []
  plan = dict(jp=torch.tensor(jp, device=base.device), js=torch.tensor(js, device=base.device), groups={})
  for g in om.active_terms:
    try:
      idx, sg = _group_mirror(om, g, jp, js, bodies)
    except ValueError:
      if g == "actor":
        raise
      continue                                          # no rule: symmetry_aug repeats the group unchanged
    plan["groups"][g] = (torch.tensor(idx, device=base.device), torch.tensor(sg, device=base.device))
  plan["idx"], plan["sign"] = plan["groups"]["actor"]
  _SYM[id(base)] = plan
  return plan


def symmetry_aug(env=None, obs=None, actions=None, **kw):
  """rsl_rl's symmetry function: returns the batch followed by its mirror image. The mirror loss reads only the actor's
  inputs. Data augmentation trains the actor and the critic on both halves, so both groups need a mirror rule (train.py
  checks this)."""
  plan = _sym_plan(env)
  out_obs = out_act = None
  if obs is not None:
    from tensordict import TensorDict
    d = {}
    for k in obs.keys():
      v = obs[k]
      if k in plan["groups"]:
        i, s = plan["groups"][k]
        d[k] = torch.cat([v, v[:, i] * s], 0)
      else:
        d[k] = torch.cat([v, v], 0)
    out_obs = TensorDict(d, batch_size=[2 * obs.batch_size[0]], device=obs.device)
  if actions is not None:
    out_act = torch.cat([actions, actions[:, plan["jp"]] * plan["js"]], 0)
  return out_obs, out_act


def joint_vel_l2(env):
  """(n,): sum over joints of the squared joint speed."""
  return (env.scene["robot"].data.joint_vel ** 2).sum(-1)


def early_relief(f, seconds=EARLY[0], scale=EARLY[1]):
  """The charge f, scaled by `scale` in the first `seconds` of each run and in full after. It leaves room to reach out
  fast with a hand or foot right after a hand-over."""
  def g(env, **kw):
    t = env.episode_length_buf.float() * env.step_dt
    return f(env, **kw) * torch.where(t <= seconds + 1e-6, torch.full_like(t, scale), torch.ones_like(t))
  g.__name__ = f"early_{getattr(f, '__name__', 'charge')}"
  return g


def handover_push(env, env_ids):
  """Continues the push that a hand start was under: the recorded force (world frame, on the torso link) for the control
  steps it had left, then cleared."""
  left = getattr(env, "_srf_hpush_left", None)
  if left is None:
    return
  ent = env.scene["robot"]
  torso = list(ent.body_names).index("torso_link")
  now, was = left > 0, env._srf_hpush_on
  for ids, f in ((torch.where(now)[0], env._srf_hpush_force), (torch.where(was & ~now)[0], torch.zeros_like(env._srf_hpush_force))):
    if len(ids):
      ent.write_external_wrench_to_sim(f[ids][:, None, :], torch.zeros_like(f[ids])[:, None, :], body_ids=[torso], env_ids=ids)
  env._srf_hpush_on = now
  env._srf_hpush_left = (left - 1).clamp(min=0)


# metrics (per-step values, which mjlab averages over each episode)
def metric_torque(env):
  """(n,): the largest torque share over the motors."""
  return torque_share(env).max(-1).values


def metric_impact(env):
  """(n,): the largest downward speed of a sole or ball near the floor, m/s."""
  h, _, v = part_points(env)
  return torch.where(h <= IMPACT_NEAR, (-v[..., 2]).clamp(min=0.0), torch.zeros_like(h)).max(-1).values


def metric_drift(env):
  """(n,): the largest sideways speed of a planted point, m/s."""
  h, _, v = part_points(env)
  return (_planted(h).float() * v[..., :2].norm(dim=-1)).max(-1).values


# ---- the starts --------------------------------------------------------------------------------------------------

try:
  from safe_recovery.backup.plan_starts import PlanStartCommand, PlanStartCommandCfg
  from safe_recovery.robot.motions import MultiMotionCommand

  class BackupStartCommand(PlanStartCommand):
    """The clip command with the six kinds of start. cfg.shares gives each kind's share; kind holds each robot's."""

    def __init__(self, cfg, env):
      super().__init__(cfg, env)
      b = np.load(cfg.tip_bank)
      sim = list(self.robot.joint_names)
      assert [str(n) for n in b["joints"]] == sim, "the tip bank's joints are not in the simulator's order"
      self.tb_state = torch.tensor(b["state"].astype(np.float32), device=self.device)
      d = np.load(cfg.motion_file)
      z = torch.as_tensor(d["body_pos_w"][:, 0, 2], device=self.device)
      ok = self.start_ok if self.start_ok is not None else torch.ones_like(z, dtype=torch.bool)
      self.low_frames = torch.where(ok & (z < LOW_Z))[0]
      assert len(self.low_frames) > 0, "no clip moment off the floor has the pelvis that low"
      cum = np.cumsum([cfg.shares[k] for k in KINDS])
      assert abs(cum[-1] - 1.0) < 1e-6, f"the start shares add up to {cum[-1]}"
      self.cum = torch.tensor(cum, dtype=torch.float32, device=self.device)
      self.kind = torch.full((self.num_envs,), KINDS.index("clip"), dtype=torch.long, device=self.device)
      self.hb = None
      if cfg.handover:                                          # handover_starts.py's bank
        h = np.load(cfg.handover)
        assert [str(n) for n in h["joints"]] == sim, "the handover bank's joints are not in the simulator's order"
        self.hb = {k: torch.tensor(h[k], device=self.device) for k in ("state", "last_action", "backlog", "lag", "push_force", "push_left")}
        self.hb["state"], self.hb["last_action"] = self.hb["state"].float(), self.hb["last_action"].float()
        self.hb["backlog"], self.hb["push_force"] = self.hb["backlog"].float(), self.hb["push_force"].float()
        self.hb["lag"], self.hb["push_left"] = self.hb["lag"].long(), self.hb["push_left"].long()
        base = self._env
        handover_slots(base, self.hb["backlog"].shape[1] - 1, self.hb["backlog"].shape[2])
        base._srf_hpush_force = torch.zeros(self.num_envs, 3, device=self.device)
        base._srf_hpush_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        base._srf_hpush_on = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
      assert self.hb is not None or cfg.shares.get("hand", 0.0) == 0.0, "handover starts need a handover bank"
      if cfg.mirror:                                            # add each plan and hand start's mirror image
        jp, js = joint_mirror(sim)
        jp_t, js_t = torch.tensor(jp, device=self.device), torch.tensor(js, device=self.device)
        n0 = len(self.ps_state)
        self.ps_state = torch.cat([self.ps_state, mirror_state(self.ps_state, jp_t, js_t)])
        self.ps_q = torch.cat([self.ps_q, self.ps_q[:, :, jp_t] * js_t])     # the hint mirrors with its start
        self.step_ids = torch.cat([self.step_ids, self.step_ids + n0])
        if self.hb is not None:
          hb = self.hb
          pf = hb["push_force"].clone()
          pf[:, 1] = -pf[:, 1]
          self.hb = dict(state=torch.cat([hb["state"], mirror_state(hb["state"], jp_t, js_t)]),
                         last_action=torch.cat([hb["last_action"], hb["last_action"][:, jp_t] * js_t]),
                         backlog=torch.cat([hb["backlog"], hb["backlog"][:, :, jp_t] * js_t]),
                         lag=torch.cat([hb["lag"], hb["lag"]]), push_force=torch.cat([hb["push_force"], pf]),
                         push_left=torch.cat([hb["push_left"], hb["push_left"]]))
        print(f"mirrored starts: {n0} plan starts (and their hints) and {len(self.hb['state']) // 2 if self.hb is not None else 0} "
              f"handover starts doubled with their mirror images", flush=True)
      print(f"backup starts: shares {cfg.shares}; tip bank {len(self.tb_state)} states; low moments {len(self.low_frames)} "
            f"(pelvis below {LOW_Z} m, off the floor)" + (f"; handover bank {len(self.hb['state'])} states" if self.hb is not None else ""), flush=True)

    def _uniform_sampling(self, env_ids):
      super()._uniform_sampling(env_ids)
      if getattr(self, "kind", None) is None:
        return
      low = env_ids[self.kind[env_ids] == KINDS.index("low")]
      if len(low):
        self.time_steps[low] = self.low_frames[torch.randint(len(self.low_frames), (len(low),), device=self.device)]

    def _kick(self, ids, top, bottom=0.0):
      """Starts ids at the clip's root pose and velocity, plus a horizontal velocity of bottom to top m/s in any
      direction and up to KICK_SPIN rad/s of roll and pitch spin. The joints keep what mjlab wrote."""
      n = len(ids)
      a = 2 * math.pi * torch.rand(n, device=self.device)
      s = bottom + (top - bottom) * torch.rand(n, device=self.device)
      root = torch.cat([self.body_pos_w[ids, 0], self.body_quat_w[ids, 0], self.body_lin_vel_w[ids, 0], self.body_ang_vel_w[ids, 0]], -1)
      root[:, 7] += s * torch.cos(a)
      root[:, 8] += s * torch.sin(a)
      root[:, 10:12] += KICK_SPIN * (2 * torch.rand(n, 2, device=self.device) - 1)
      self.robot.write_root_state_to_sim(root, env_ids=ids)

    def _resample_command(self, env_ids):
      u = torch.rand(len(env_ids), device=self.device)
      self.kind[env_ids] = torch.searchsorted(self.cum, u.contiguous(), right=True).clamp(max=len(KINDS) - 1)
      MultiMotionCommand._resample_command(self, env_ids)        # a clip moment for every robot
      self.plan_id[env_ids] = -1
      kind = self.kind[env_ids]
      ids = env_ids[kind == KINDS.index("plan")]
      if len(ids):
        from_step = torch.rand(len(ids), device=self.device) < self.cfg.step_share
        k = torch.where(from_step, self.step_ids[torch.randint(len(self.step_ids), (len(ids),), device=self.device)],
                        torch.randint(len(self.ps_state), (len(ids),), device=self.device))
        self._write(ids, self.ps_state[k])
        self.plan_id[ids] = k
      ids = env_ids[kind == KINDS.index("tip")]
      if len(ids):
        s = self.tb_state[torch.randint(len(self.tb_state), (len(ids),), device=self.device)].clone()
        spin = TIP_SPIN[0] + (TIP_SPIN[1] - TIP_SPIN[0]) * torch.rand(len(ids), 1, device=self.device)
        s[:, 7:13] *= spin                                      # in a rigid turn every velocity scales with the spin
        self._write(ids, s)
      ids = env_ids[kind == KINDS.index("kick")]
      if len(ids):
        self._kick(ids, KICK[1], KICK[0])
      ids = env_ids[kind == KINDS.index("low")]
      ids = ids[torch.rand(len(ids), device=self.device) < 0.5]
      if len(ids):
        self._kick(ids, LOW_KICK)
      if getattr(self, "hb", None) is not None:
        base = self._env
        base._srf_bl_pending[env_ids] = False
        base._srf_lag_next[env_ids] = -1
        base._srf_hpush_left[env_ids] = 0
        ids = env_ids[kind == KINDS.index("hand")]
        if len(ids):                                            # the state where the switch handed over
          j = torch.randint(len(self.hb["state"]), (len(ids),), device=self.device)
          self._write(ids, self.hb["state"][j])
          am = base.action_manager
          am._action[ids] = self.hb["last_action"][j]           # the last action sent (tracker and backup blended)
          am._prev_action[ids] = self.hb["last_action"][j]
          if hasattr(am, "_prev_prev_action"):
            am._prev_prev_action[ids] = self.hb["last_action"][j]
          base._srf_backlog[ids] = self.hb["backlog"][j]
          base._srf_bl_pending[ids] = True
          base._srf_lag_next[ids] = self.hb["lag"][j]
          base._srf_hpush_force[ids] = self.hb["push_force"][j]
          base._srf_hpush_left[ids] = self.hb["push_left"][j]

    def _write(self, ids, s):
      root = s[:, :13].clone()
      root[:, :3] += self._env.scene.env_origins[ids]          # saved relative to the robot's origin on the floor
      self.robot.write_root_state_to_sim(root, env_ids=ids)
      self.robot.write_joint_state_to_sim(s[:, 13:36], s[:, 36:59], env_ids=ids)

  @dataclass(kw_only=True)
  class BackupStartCommandCfg(PlanStartCommandCfg):
    tip_bank: str = ""
    shares: dict = None
    handover: str = ""
    mirror: bool = False

    def build(self, env):
      return BackupStartCommand(self, env)

except ImportError:
  pass


def start_kind(k):
  """A metric: 1 for robots whose run began with start kind k."""
  def f(env):
    return (env.command_manager.get_term("motion").kind == KINDS.index(k)).float()
  return f


# ---- the environment ---------------------------------------------------------------------------------------------

def _bodies():
  """The names of the robot's links that have mass."""
  from safe_recovery.robot import g1_ball
  spec = g1_ball.get_ball_spec()
  return tuple(b.name for b in spec.bodies if b.name != "world" and b.mass > 0)


def backup_env_cfg(motion, map_path, plan_starts, tip_bank, shares=None, weights=None, play=False, handover="", early=None, mirror=False, hand_brake_weight=0.0,
               hand_brake_v0=BRAKE_V0, touch_charge=0.0):
  """The final environment's config.

  motion, map_path    the joined clips (robot/motions.py) and a safety map with the floor input (stance_env.py)
  plan_starts         plan_bank.py's starts file, used with hint weight 1.0 and step_share 0.5
  tip_bank            tip_starts.py's bank
  shares, weights     replace SHARES and WEIGHTS
  handover            handover_starts.py's bank for the hand starts; their share is shares["hand"]
  early               (seconds, scale): the action change and joint speed charges at scale at the start of each run
  mirror              also use the mirror image of every plan start and hand start
  hand_brake_weight   weight of hand_brake, with the speed hand_brake_v0 (m/s) allowed at the floor; 0 leaves it out
  touch_charge        the one-time charge for a forbidden contact; 0 leaves it out
  """
  from mjlab.envs.mdp import dr
  from mjlab.envs.mdp.events import apply_body_impulse
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.metrics_manager import MetricsTermCfg
  from mjlab.managers.observation_manager import ObservationTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from safe_recovery.backup.plan_starts import plan_start_env_cfg
  shares = dict(SHARES if shares is None else shares)
  weights = dict(WEIGHTS if weights is None else weights)
  cfg = plan_start_env_cfg(motion, map_path, plan_starts, hint=1.0, plan_share=shares["plan"], step_share=0.5, play=play)
  old = cfg.commands["motion"]
  cfg.commands["motion"] = BackupStartCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init and f.name not in ("shares", "handover", "mirror")},
                                             tip_bank=os.path.abspath(tip_bank), shares=shares,
                                             handover=os.path.abspath(handover) if handover else "", mirror=bool(mirror))
  for k in ("base_com", "foot_friction", "push_robot"):
    cfg.events.pop(k, None)
  bodies = _bodies()
  assert "torso_link" in bodies
  scale = (0.5 * math.log(MASS[0]), 0.5 * math.log(MASS[1]))         # pseudo_inertia scales mass by e^(2 alpha)
  cfg.events["grip"] = EventTermCfg(mode="reset", func=dr.geom_friction, params=dict(
      asset_cfg=SceneEntityCfg("robot", geom_names=GRIP_GEOMS), operation="abs", ranges=GRIP, shared_random=True))
  cfg.events["links"] = EventTermCfg(mode="reset", func=dr.pseudo_inertia, params=dict(
      asset_cfg=SceneEntityCfg("robot", body_names=tuple(b for b in bodies if b != "torso_link")), alpha_range=scale, t_range=(-COM_SHIFT, COM_SHIFT)))
  cfg.events["torso"] = EventTermCfg(mode="reset", func=dr.pseudo_inertia, params=dict(
      asset_cfg=SceneEntityCfg("robot", body_names=("torso_link",)), alpha_range=scale, t_range=(-TORSO_SHIFT, TORSO_SHIFT)))
  cfg.events["lag"] = EventTermCfg(mode="reset", func=resample_lag, params=dict(max_lag=MAX_LAG))
  cfg.events["nudge"] = EventTermCfg(mode="step", func=apply_body_impulse, params=dict(
      asset_cfg=SceneEntityCfg("robot", body_names=("torso_link",)), force_range=(-NUDGE_N, NUDGE_N), torque_range=(-NUDGE_NM, NUDGE_NM),
      duration_s=NUDGE_S, cooldown_s=NUDGE_EVERY))
  cfg.rewards["joint_vel"] = RewardTermCfg(func=joint_vel_l2, weight=weights["joint_vel"], params=dict())
  cfg.rewards["torque_peak"] = RewardTermCfg(func=torque_peak, weight=weights["torque_peak"], params=dict())
  cfg.rewards["impact"] = RewardTermCfg(func=impact, weight=weights["impact"], params=dict())
  cfg.rewards["hold_drift"] = RewardTermCfg(func=hold_drift, weight=weights["hold_drift"], params=dict())
  if hand_brake_weight:                                         # early does not apply to this term
    cfg.rewards["hand_brake"] = RewardTermCfg(func=hand_brake, weight=-abs(hand_brake_weight), params=dict(v0=float(hand_brake_v0)))
  if touch_charge:
    assert set(cfg.terminations) == {"time_out", "floor_touch"}, f"terminations: {list(cfg.terminations)}"
    cfg.rewards["touch_charge"] = RewardTermCfg(func=forbidden_touch, weight=-abs(touch_charge), params=dict())
  cfg.metrics["ball_down_left"] = MetricsTermCfg(func=ball_down(0), params=dict())
  cfg.metrics["ball_down_right"] = MetricsTermCfg(func=ball_down(1), params=dict())
  critic = cfg.observations["critic"].terms
  critic["delay"] = ObservationTermCfg(func=obs_lag)
  critic["grip"] = ObservationTermCfg(func=obs_grip)
  cfg.metrics["torque_share"] = MetricsTermCfg(func=metric_torque, params=dict())
  cfg.metrics["impact_speed"] = MetricsTermCfg(func=metric_impact, params=dict())
  cfg.metrics["drift"] = MetricsTermCfg(func=metric_drift, params=dict())
  for k in KINDS[1:4] + (("hand",) if shares.get("hand", 0.0) > 0 else ()):
    cfg.metrics[f"from_{k}"] = MetricsTermCfg(func=start_kind(k), params=dict())
  if handover:
    cfg.events["handover_push"] = EventTermCfg(mode="step", func=handover_push, params=dict())
  if early is not None:
    rate = [k for k in cfg.rewards if "action_rate" in k]
    assert len(rate) == 1, f"action change charges: {rate}"
    for k in rate + ["joint_vel"]:
      cfg.rewards[k].func = early_relief(cfg.rewards[k].func, *early)
  return cfg
