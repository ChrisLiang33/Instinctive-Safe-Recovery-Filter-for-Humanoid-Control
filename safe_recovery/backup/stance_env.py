"""Base environment of the backup policy: from any state off the floor, reach the three-point stance and hold it still.

The three-point stance is both soles and either hand's ball within 1 cm of the floor, with no forbidden part touching
it. plan_starts.py and env.py build on this environment; env.py is the final one and lists the full reward.

  starts    moments of the motion clips with no forbidden part on the floor, drawn evenly. The clip only picks the
            start: the policy never sees it, and a clip that ends stays on its last frame, so nothing moves the robot.
            Runs last 10 s.
  ending    a run ends early when a forbidden part touches the floor (tracker/barrier.py, floor_touch).
  actor     75 inputs: the pelvis's angular velocity, joint angles, joint speeds, the last action, and the gravity
            direction in the pelvis frame. The robot has all of them from its IMU and joint encoders.
  critic    (training only) also the link poses, the pelvis's linear velocity and the heights of the four stance points.

Reward terms (no tracking terms):
  stance_contact   +1.5  P = k(left sole) k(right sole) max(k(left ball), k(right ball)), where a point at height z pays
                         k = 0.8 exp(-d / 0.05 m) + 0.2 exp(-d / 0.30 m), d = max(z - 0.01 m, 0). The sharp part rewards
                         contact; the gentle part pays a hand going down all the way from standing height. Because the
                         three points multiply, standing on both feet alone earns about 2% of the full pay.
  stance_rest      +1.0  P exp(-|v|^2 / 0.25) exp(-|L/m|^2 / 0.04), where v is the centre of mass velocity in m/s and
                         L/m the angular momentum about it per unit mass in m^2/s. It pays for rest in the stance only.
  action_rate_l2   -0.2  squared change of the action from step to step, at twice the tracking task's weight
  joint_limit and self_collisions stay as in the tracking task.

The safety map file is loaded for its input features only (the floor gaps and the momentum); no term here uses h.
"""
import json
import os

import torch

from safe_recovery.tracker.barrier import STANCE_NEAR, STANCE_SCALE, _map, _stance

RAMP_SCALE = 0.30                      # m: how fast the gentle part of each point's pay falls off
RAMP_SHARE = 0.20                      # its share of the point's pay
DROPPED = ("command", "motion_anchor_pos_b", "motion_anchor_ori_b")
TRACKING_TERMINATIONS = ("anchor_pos", "anchor_ori", "ee_body_pos")
# input layout of a tracker checkpoint (robot/g1_ball.py's task), for starting the backup policy from its weights
OLD_LAYOUT = {
  "actor": [("command", 46), ("motion_anchor_ori_b", 6), ("base_ang_vel", 3), ("joint_pos", 23), ("joint_vel", 23), ("actions", 23)],
  "critic": [("command", 46), ("motion_anchor_pos_b", 3), ("motion_anchor_ori_b", 6), ("body_pos", 42), ("body_ori", 84),
             ("base_lin_vel", 3), ("base_ang_vel", 3), ("joint_pos", 23), ("joint_vel", 23), ("actions", 23)],
}


def point_pay(height):
  """One stance point's pay in [0, 1] for its height above the floor, m."""
  d = (height - STANCE_NEAR).clamp(min=0.0)
  return (1.0 - RAMP_SHARE) * torch.exp(-d / STANCE_SCALE) + RAMP_SHARE * torch.exp(-d / RAMP_SCALE)


def full_stance(env):
  """(n,): P, the pay of the left sole x the right sole x the better of the two balls."""
  k = point_pay(_stance(env).heights(env.scene["robot"]))
  return k[:, 0] * k[:, 1] * torch.maximum(k[:, 2], k[:, 3])


def in_stance(env):
  """(n,): 1 where both soles and a ball are within STANCE_NEAR of the floor, else 0."""
  hs = _stance(env).heights(env.scene["robot"])
  return ((hs[:, 0] <= STANCE_NEAR) & (hs[:, 1] <= STANCE_NEAR) & (hs[:, 2:].min(-1).values <= STANCE_NEAR)).float()


def stance_rest(env, map_path):
  """(n,): P times a term for rest, from the centre of mass velocity and the angular momentum per unit mass."""
  m = _map(env, map_path)
  m.h()                                # computes this step's map features
  f = m._f
  return full_stance(env) * torch.exp(-(f[:, 3:6] ** 2).sum(-1) / 0.25) * torch.exp(-(f[:, 6:9] ** 2).sum(-1) / 0.04)


def obs_heights(env):
  """(n, 4): heights of the left sole, right sole, left ball and right ball above the floor, m."""
  return _stance(env).heights(env.scene["robot"]).clamp(0.0, 2.0)


def stance_obs(cfg, play=False):
  """Gives cfg the backup policy's inputs: the tracking task's without the command, plus the gravity direction."""
  from mjlab.envs.mdp.observations import projected_gravity
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  from mjlab.utils.noise import UniformNoiseCfg as Unoise
  actor = {k: v for k, v in cfg.observations["actor"].terms.items() if k not in DROPPED}
  actor["projected_gravity"] = ObservationTermCfg(func=projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
  critic = {k: v for k, v in cfg.observations["critic"].terms.items() if k not in DROPPED}
  critic["projected_gravity"] = ObservationTermCfg(func=projected_gravity)
  critic["stance_heights"] = ObservationTermCfg(func=obs_heights)
  cfg.observations["actor"] = ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=not play)
  cfg.observations["critic"] = ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False)
  return cfg


def stance_env_cfg(motion, map_path, play=False, floor_end=True):
  """The base environment's config. motion: a file joined by robot/motions.py; map_path: a safety map with the floor
  input. floor_end=False drops the ending on a forbidden contact and allows starts on the floor."""
  from dataclasses import fields
  from safe_recovery.robot import g1_ball
  from safe_recovery.tracker.barrier import floor_touch
  from safe_recovery.robot.motions import MultiMotionCommandCfg
  from mjlab.managers.metrics_manager import MetricsTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg

  cfg = g1_ball.ball_tracking_env_cfg(play=play)
  old = cfg.commands["motion"]
  cfg.commands["motion"] = MultiMotionCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init})
  cmd = cfg.commands["motion"]
  cmd.motion_file = os.path.abspath(motion)
  cmd.sampling_mode = "uniform"
  cmd.hold_at_end = True
  cfg.events.pop("push_robot", None)
  for k in TRACKING_TERMINATIONS:
    cfg.terminations.pop(k, None)
  if floor_end:
    cfg.terminations["floor_touch"] = TerminationTermCfg(func=floor_touch, time_out=False, params=dict(map_path=map_path))
    cmd.off_floor_starts = True
  for k in [k for k in cfg.rewards if k.startswith("motion_")]:
    cfg.rewards.pop(k)
  cfg.rewards["action_rate_l2"].weight = 2.0 * cfg.rewards["action_rate_l2"].weight
  cfg.rewards["stance_contact"] = RewardTermCfg(func=full_stance, weight=1.5, params=dict())
  cfg.rewards["stance_rest"] = RewardTermCfg(func=stance_rest, weight=1.0, params=dict(map_path=map_path))
  stance_obs(cfg, play)
  metrics = dict(cfg.metrics or {}) if hasattr(cfg, "metrics") else {}
  metrics["full_stance"] = MetricsTermCfg(func=full_stance, params=dict())
  metrics["in_stance"] = MetricsTermCfg(func=in_stance, params=dict())
  cfg.metrics = metrics
  return cfg


def is_stance(checkpoint):
  """True if the filter.json beside the checkpoint marks it as a backup policy (train.py writes it)."""
  p = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "filter.json")
  return os.path.exists(p) and bool(json.load(open(p)).get("stance", False))


def _remap(t, old, new, fill):
  """Reorders the last axis of t from the input layout `old` to `new`; inputs that only `new` has are set to fill."""
  at, i = {}, 0
  for name, d in old:
    at[name] = (i, d)
    i += d
  assert i == t.shape[-1], f"layout of {i} inputs, tensor has {t.shape[-1]}"
  parts = []
  for name, d in new:
    if name in at:
      a, d0 = at[name]
      assert d0 == d, f"{name}: {d0} inputs before, {d} now"
      parts.append(t[..., a:a + d])
    else:
      parts.append(torch.full(t.shape[:-1] + (d,), fill, dtype=t.dtype))
  return torch.cat(parts, -1)


def reshape_init(src, dst, env):
  """Saves at dst a tracker checkpoint (src) changed to read the backup policy's inputs. Inputs that both policies have
  keep their weights and normaliser, dropped ones are removed, and new ones start at zero weight (normaliser mean 0,
  spread 1). The optimiser's moments of the two first layers get the same treatment. The iteration count restarts."""
  import numpy as np
  om = env.unwrapped.observation_manager
  new = {g: [(n, int(np.prod(d))) for n, d in zip(om.active_terms[g], om.group_obs_term_dim[g])] for g in ("actor", "critic")}
  c = torch.load(src, map_location="cpu", weights_only=False)
  shapes = {}
  for g in ("actor", "critic"):
    sd = c[f"{g}_state_dict"]
    w = sd["mlp.0.weight"]
    shapes[tuple(w.shape)] = g
    sd["mlp.0.weight"] = _remap(w, OLD_LAYOUT[g], new[g], 0.0)
    for k, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
      sd[k] = _remap(sd[k], OLD_LAYOUT[g], new[g], fill)
    print(f"{g}: first layer {tuple(w.shape)} changed to {tuple(sd['mlp.0.weight'].shape)}; inputs now {[n for n, _ in new[g]]}", flush=True)
  assert len(shapes) == 2, "the actor's and the critic's first layers have the same shape"
  done = {"actor": 0, "critic": 0}
  for st in c["optimizer_state_dict"]["state"].values():
    for k, v in st.items():
      if torch.is_tensor(v) and tuple(v.shape) in shapes:
        g = shapes[tuple(v.shape)]
        st[k] = _remap(v, OLD_LAYOUT[g], new[g], 0.0)
        done[g] += 1
  assert done == {"actor": 2, "critic": 2}, f"expected the two Adam moments of each first layer, did {done}"
  c["iter"] = 0
  torch.save(c, dst)
  print(f"{src} reshaped for the backup policy's inputs, saved {dst}", flush=True)
  return dst
