"""Adds starts from trajectory-optimization plans and a joint-angle hint to the backup policy's base environment.

Some recoveries, such as the larger forward tips, need a step. Two changes to stance_env.py let the policy find it:
  starts   a share of the robots (plan_share) start from states the planner solved, the rest from clip moments. A share
           of the plan starts (step_share) is drawn from plans with a step, the rest from all plans.
  reward   stance_contact is removed, so lifting a foot during a catch costs nothing. stance_rest gets weight 2.5, the
           sum of the two old weights, so a held stance pays the same. Added with weight 1.0: plan_hint =
           exp(-mean squared joint error / 0.8^2), in rad, for the plan's 1.6 s, for robots started from a plan.
The plan is only a reward: neither the actor nor the critic sees it. A forbidden contact still ends the run.

The starts file comes from plan_bank.py:
  state    (n, 59): pelvis position relative to the robot's origin on the floor, quaternion (w, x, y, z), linear and
           angular velocity in world axes, 23 joint angles, 23 joint speeds
  q_ref    (n, 81, 23): the plan's joint angles every 0.02 s
  step     (n,): whether the plan takes a step
  joints   (23,): the joint names of those columns
"""
from dataclasses import dataclass, fields

import numpy as np
import torch

HINT_STD = 0.8          # rad: the hint's width (root mean square joint error), so it keeps a slope 1 rad off the plan
REST_WEIGHT = 2.5       # stance_env.py's stance_contact 1.5 + stance_rest 1.0

try:
  from safe_recovery.robot.motions import MultiMotionCommand, MultiMotionCommandCfg

  class PlanStartCommand(MultiMotionCommand):
    """The clip command, with a share of the restarts placed in a plan's start state. plan_id holds each robot's plan
    (-1: started from a clip moment)."""

    def __init__(self, cfg, env):
      super().__init__(cfg, env)
      d = np.load(cfg.plan_starts)
      sim = [n for n in self.robot.joint_names]
      plan = [str(n) for n in d["joints"]]
      perm = [plan.index(n) for n in sim]                    # plan columns in the simulator's joint order
      s = d["state"].astype(np.float32)
      s = np.concatenate([s[:, :13], s[:, 13:36][:, perm], s[:, 36:59][:, perm]], 1)
      self.ps_state = torch.tensor(s, device=self.device)
      self.ps_q = torch.tensor(d["q_ref"][:, :, perm].astype(np.float32), device=self.device)
      self.ps_last = self.ps_q.shape[1] - 1
      self.step_ids = torch.tensor(np.where(d["step"])[0], device=self.device)
      self.plan_id = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
      print(f"plan starts: {len(s)} states, {len(self.step_ids)} with a step; share {cfg.plan_share}, of those from steps {cfg.step_share}", flush=True)

    def _resample_command(self, env_ids):
      super()._resample_command(env_ids)
      self.plan_id[env_ids] = -1
      ids = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.plan_share]
      if len(ids) == 0:
        return
      from_step = torch.rand(len(ids), device=self.device) < self.cfg.step_share
      k = torch.where(from_step, self.step_ids[torch.randint(len(self.step_ids), (len(ids),), device=self.device)],
                      torch.randint(len(self.ps_state), (len(ids),), device=self.device))
      s = self.ps_state[k]
      root = s[:, :13].clone()
      root[:, :3] += self._env.scene.env_origins[ids]          # saved relative to the robot's origin on the floor
      self.robot.write_root_state_to_sim(root, env_ids=ids)
      self.robot.write_joint_state_to_sim(s[:, 13:36], s[:, 36:59], env_ids=ids)
      self.plan_id[ids] = k

  @dataclass(kw_only=True)
  class PlanStartCommandCfg(MultiMotionCommandCfg):
    plan_starts: str = ""
    plan_share: float = 0.5
    step_share: float = 0.5

    def build(self, env):
      return PlanStartCommand(self, env)

except ImportError:
  pass


def plan_hint(env):
  """(n,): exp(-mean squared joint error / HINT_STD^2) against the plan, 0 after the plan's end or without a plan."""
  cmd = env.command_manager.get_term("motion")
  k = env.episode_length_buf.long()
  on = (cmd.plan_id >= 0) & (k <= cmd.ps_last)
  ref = cmd.ps_q[cmd.plan_id.clamp(min=0), k.clamp(max=cmd.ps_last)]
  err = ((env.scene["robot"].data.joint_pos - ref) ** 2).mean(-1)
  return on.float() * torch.exp(-err / HINT_STD ** 2)


def from_plan(env):
  """(n,): 1 for robots that started from a plan (a metric)."""
  cmd = env.command_manager.get_term("motion")
  return (cmd.plan_id >= 0).float()


def plan_start_env_cfg(motion, map_path, starts, hint=1.0, plan_share=0.5, step_share=0.5, play=False):
  """stance_env.py's config with plan starts. starts: plan_bank.py's file; hint: the weight of plan_hint."""
  from mjlab.managers.metrics_manager import MetricsTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from safe_recovery.backup.stance_env import stance_env_cfg
  cfg = stance_env_cfg(motion, map_path, play=play)
  old = cfg.commands["motion"]
  cfg.commands["motion"] = PlanStartCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init}, plan_starts=starts,
                                               plan_share=plan_share, step_share=step_share)
  cfg.rewards.pop("stance_contact")
  cfg.rewards["stance_rest"].weight = REST_WEIGHT
  cfg.rewards["plan_hint"] = RewardTermCfg(func=plan_hint, weight=hint, params=dict())
  cfg.metrics["from_plan"] = MetricsTermCfg(func=from_plan, params=dict())
  return cfg
