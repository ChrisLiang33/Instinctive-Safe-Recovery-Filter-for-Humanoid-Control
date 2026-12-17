"""Train the base tracking policy for the ball-hand G1 on many clips at once.

    python -m safe_recovery.tracker.train_base <clips.npz> [--run base] [--iterations 10000] [--envs 4096] [--resume]

The task is G1-BallHand-Tracking (robot/g1_ball.py): Unitree's G1 motion-tracking task without state estimation, on the
ball-hand robot with the motors' torque-speed limits. Its motion command is replaced by MultiMotionCommand (robot/motions.py),
so a robot that reaches the end of its clip restarts at another moment of the joined clips. The rest of the recipe is
unchanged, small velocity kicks and randomized starts included.

It uses mjlab's plain on-policy runner, because the tracking runner exports the whole motion set with every checkpoint.
Checkpoints and TensorBoard logs go to ./runs/<run>.
"""
import argparse
import glob
import os
import re
from dataclasses import asdict, fields
from pathlib import Path


def newest_checkpoint(log_dir):
  found = [(int(re.search(r"model_(\d+)\.pt$", p).group(1)), p) for p in glob.glob(os.path.join(log_dir, "model_*.pt"))]
  return max(found) if found else (0, None)


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("motion")
  ap.add_argument("--run", default="base")
  ap.add_argument("--iterations", type=int, default=10000)
  ap.add_argument("--envs", type=int, default=4096)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--resume", action="store_true")
  a = ap.parse_args()
  motion = os.path.abspath(a.motion)
  log_dir = Path("runs").absolute() / a.run
  log_dir.mkdir(parents=True, exist_ok=True)
  done, checkpoint = newest_checkpoint(str(log_dir)) if a.resume else (0, None)
  if done >= a.iterations:
    print(f"{a.run}: already at iteration {done}, nothing to do")
    return

  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  from safe_recovery.robot.motions import MultiMotionCommandCfg
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from mjlab.utils.os import dump_yaml
  from mjlab.utils.torch import configure_torch_backends

  g1_ball.register()
  configure_torch_backends()
  cfg = load_env_cfg(g1_ball.TASK)
  agent = load_rl_cfg(g1_ball.TASK)
  old = cfg.commands["motion"]
  cfg.commands["motion"] = MultiMotionCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init})
  cfg.commands["motion"].motion_file = motion
  cfg.scene.num_envs = a.envs
  cfg.seed = a.seed
  agent.seed = a.seed
  agent.logger = "tensorboard"
  agent.experiment_name = "safe_recovery_base"
  agent.run_name = a.run
  agent.max_iterations = a.iterations
  device = "cuda:0"
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), str(log_dir), device)
  if checkpoint:
    runner.load(checkpoint)
  dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent))
  print(f"{a.run}: {a.envs} robots, iterations {done} to {a.iterations}, motion {motion}, logs in {log_dir}", flush=True)
  runner.learn(num_learning_iterations=a.iterations - done, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
