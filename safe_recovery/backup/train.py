"""Trains the backup policy with PPO (rsl_rl through mjlab), in one of the three environments of this folder.

The flags pick the environment. Each stage can start from the checkpoint of an earlier one (--init):
  base stance       no environment flag: stance_env.py, starts from clip moments only
  plan starts       --step-starts plan_starts.npz: plan_starts.py, part of the starts from plans, with their hint
  full environment  --step-starts with --tip-bank tip_bank.npz: env.py, with its starts, randomisation and charges.
                    --handover adds the hand starts and --early the relief at the start of each run.
  fine-tuning       the full environment with --hand-brake, --touch-charge and the mirror options: --mirror-starts
                    (mirrored starts), --symmetry-aug (mirrored training samples), --symmetry (mirror loss)

--init takes a tracker checkpoint, whose weights are reshaped to the backup policy's inputs (stance_env.py,
reshape_init), or a backup checkpoint, whose weights are used as they are. The safety map supplies the floor gaps that
end a run and the momentum in the rest term; its value h is not used.

Usage:
    python -m safe_recovery.backup.train joined.npz --map map.pt --init tracker.pt --run stance
Options of the final policy's last stage, with --init on an earlier backup checkpoint:
    --iterations 4000 --step-starts plan_starts.npz --tip-bank tip_bank.npz --handover handover.npz --hand-share 0.5
    --early 0.4:0.5 --hand-brake 5 --hand-brake-v0 2.0 --touch-charge 12 --mirror-starts --symmetry-aug --symmetry 0.5

Checkpoints and TensorBoard logs go to runs/<run> in the working directory. filter.json there records the settings and
marks the checkpoints as a backup policy for the other scripts.
"""
import argparse
import json

import numpy as np
import os
from dataclasses import asdict
from pathlib import Path


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser(description="Trains the backup policy.")
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("--map", required=True, help="a safety map with the floor input")
  ap.add_argument("--init", default="", help="checkpoint to start from: a tracker or a backup policy (default: from scratch)")
  ap.add_argument("--run", default="backup", help="name of the run's folder under runs/")
  ap.add_argument("--iterations", type=int, default=10000)
  ap.add_argument("--envs", type=int, default=4096, help="robots simulated at once")
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--resume", action="store_true", help="continue from this run's newest checkpoint")
  ap.add_argument("--step-starts", default="", help="plan_bank.py's starts file: part of the starts from plans, with the hint")
  ap.add_argument("--hint", type=float, default=1.0, help="plan starts stage: the hint's weight (with --tip-bank it is 1.0)")
  ap.add_argument("--plan-share", type=float, default=0.5, help="plan starts stage: the share of starts from plans (with --tip-bank, env.py's shares apply)")
  ap.add_argument("--step-share", type=float, default=0.5, help="plan starts stage: of those, the share drawn from plans with a step (with --tip-bank it is 0.5)")
  ap.add_argument("--std", type=float, default=0.0, help="with --init of a backup policy: reset its action noise to this (0: keep)")
  ap.add_argument("--tip-bank", default="", help="train in the full environment (env.py), with this tip bank (tip_starts.py); needs --step-starts")
  ap.add_argument("--handover", default="", help="with --tip-bank: handover_starts.py's bank, for the hand starts")
  ap.add_argument("--hand-share", type=float, default=0.5, help="with --handover: the hand starts' share; the other kinds keep their proportions in the rest")
  ap.add_argument("--early", default="", help="with --tip-bank: SECONDS:SCALE, the action change and joint speed charges at SCALE for the first SECONDS of a run")
  ap.add_argument("--hand-brake", type=float, default=0.0, help="with --tip-bank: weight of the charge on hands that come down too fast (env.py, hand_brake; 0: off)")
  ap.add_argument("--mirror-starts", action="store_true", help="with --tip-bank: also use the mirror image of every plan start and hand start")
  ap.add_argument("--symmetry", type=float, default=0.0, help="weight of rsl_rl's mirror loss on the actor (0: off); "
                  "can be combined with --symmetry-aug")
  ap.add_argument("--symmetry-aug", action="store_true", help="rsl_rl's symmetry data augmentation: the actor and the critic "
                  "also train on the mirror image of every sample")
  ap.add_argument("--hand-brake-v0", type=float, default=None, help="hand speed that --hand-brake allows at the floor, m/s (default 1.5)")
  ap.add_argument("--touch-charge", type=float, default=0.0, help="with --tip-bank: one-time charge for a forbidden contact (0: none)")
  a = ap.parse_args()
  map_path = os.path.abspath(a.map)
  log_dir = Path("runs").absolute() / a.run
  log_dir.mkdir(parents=True, exist_ok=True)

  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  from safe_recovery.backup.stance_env import is_stance, reshape_init, stance_env_cfg
  from safe_recovery.backup.plan_starts import plan_start_env_cfg
  from safe_recovery.tracker.train import newest_checkpoint
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from mjlab.utils.os import dump_yaml
  from mjlab.utils.torch import configure_torch_backends

  g1_ball.register()
  configure_torch_backends()
  if a.tip_bank:
    from safe_recovery.backup.env import backup_env_cfg
    assert a.step_starts, "--tip-bank also needs the plan starts (--step-starts)"
    shares, early = None, None
    if a.handover:
      from safe_recovery.backup.env import SHARES
      shares = {k: (1.0 - a.hand_share) * v for k, v in SHARES.items()}
      shares["hand"] = a.hand_share
    if a.early:
      early = tuple(float(x) for x in a.early.split(":"))
    cfg = backup_env_cfg(a.motion, map_path, os.path.abspath(a.step_starts), os.path.abspath(a.tip_bank), shares=shares,
                     handover=os.path.abspath(a.handover) if a.handover else "", early=early, mirror=a.mirror_starts,
                     hand_brake_weight=a.hand_brake, touch_charge=a.touch_charge,
                     **({} if a.hand_brake_v0 is None else dict(hand_brake_v0=a.hand_brake_v0)))
  elif a.step_starts:
    cfg = plan_start_env_cfg(a.motion, map_path, os.path.abspath(a.step_starts), hint=a.hint, plan_share=a.plan_share, step_share=a.step_share)
  else:
    cfg = stance_env_cfg(a.motion, map_path)
  agent = load_rl_cfg(g1_ball.TASK)
  cfg.scene.num_envs = a.envs
  cfg.seed = a.seed
  agent.seed = a.seed
  agent.logger = "tensorboard"
  agent.experiment_name = "safe_recovery_backup"
  agent.run_name = a.run
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  if a.tip_bank:
    from safe_recovery.backup.env import MAX_LAG, add_random_latency
    add_random_latency(env.unwrapped, MAX_LAG)
  train_cfg = asdict(agent)
  if a.mirror_starts or a.symmetry or a.symmetry_aug:   # the mirror needs a symmetric pose and action scale
    import torch
    from safe_recovery.backup.env import joint_mirror
    jp, js = joint_mirror(list(env.unwrapped.scene["robot"].joint_names))
    term = env.unwrapped.action_manager._terms["joint_pos"]
    off, sc = term._offset[0].cpu().numpy(), term._scale[0].cpu().numpy()
    assert np.allclose(off[jp] * js, off, atol=1e-6) and np.allclose(sc[jp], sc), "the default pose or action scale is not mirror-symmetric"
  if a.symmetry or a.symmetry_aug:
    from safe_recovery.backup.env import _sym_plan, symmetry_aug
    if a.symmetry_aug:
      groups = _sym_plan(env)["groups"]
      assert "actor" in groups and "critic" in groups, f"mirrored groups: {list(groups)}"
    train_cfg["algorithm"]["symmetry_cfg"] = dict(use_data_augmentation=bool(a.symmetry_aug), use_mirror_loss=a.symmetry > 0,
                                                  mirror_loss_coeff=float(a.symmetry), data_augmentation_func=symmetry_aug)
  runner = MjlabOnPolicyRunner(env, train_cfg, str(log_dir), "cuda:0")
  start = a.init
  if a.resume:
    k, p = newest_checkpoint(str(log_dir))
    start = p or start
  elif start and is_stance(start):
    # a backup policy already reads these inputs, so its weights stay. The iteration count restarts at 0. A larger
    # action noise (--std) makes the policy try new movements, such as a step.
    import torch
    c = torch.load(start, map_location="cpu", weights_only=False)
    c["iter"] = 0
    if a.std > 0:
      c["actor_state_dict"]["distribution.std_param"].fill_(a.std)
    start = str(log_dir / "init_stance.pt")
    torch.save(c, start)
    if a.tip_bank and c["critic_state_dict"]["mlp.0.weight"].shape[1] == 208:
      # 208 inputs: a critic from before env.py, whose critic also reads the delay and the friction (added at weight 0)
      from safe_recovery.tracker.train import pad_critic
      pad_critic(start, start, 2)
  elif start:
    start = reshape_init(start, str(log_dir / "init_stance.pt"), env)
  if start:
    runner.load(start)
  json.dump(dict(stance=True, tip_bank=os.path.abspath(a.tip_bank) if a.tip_bank else "", handover=os.path.abspath(a.handover) if a.handover else "",
                 hand_brake=a.hand_brake, hand_brake_v0=a.hand_brake_v0, touch_charge=a.touch_charge, mirror_starts=bool(a.mirror_starts),
                 symmetry=a.symmetry, symmetry_aug=bool(a.symmetry_aug),
                 hand_share=a.hand_share if a.handover else 0.0, early=a.early, step_starts=os.path.abspath(a.step_starts) if a.step_starts else "", hint=a.hint if a.step_starts else 0.0,
                 plan_share=a.plan_share if a.step_starts else 0.0, step_share=a.step_share if a.step_starts else 0.0, std=a.std,
                 motion=os.path.abspath(a.motion), map=map_path, init=os.path.abspath(a.init) if a.init else "",
                 started_from=start, envs=a.envs, seed=a.seed, rewards={k: r.weight for k, r in cfg.rewards.items()},
                 terminations=list(cfg.terminations), actor_inputs=list(cfg.observations["actor"].terms),
                 critic_inputs=list(cfg.observations["critic"].terms)),
            open(log_dir / "filter.json", "w"), indent=1)
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent))
  print(f"backup policy {a.run}: {a.envs} robots, from {start or 'scratch'} (iteration {runner.current_learning_iteration}), "
        f"{a.iterations} iterations, rewards {[(k, r.weight) for k, r in cfg.rewards.items()]}, logs in {log_dir}", flush=True)
  runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
