"""Train the tracker with barrier rewards, with the switch to the backup policy in the loop.

    python -m safe_recovery.tracker.train <clips.npz> --map <map.pt> --init <checkpoint.pt> [--run name] [--iterations N]

The task is the ball-hand G1's motion-tracking task (robot/g1_ball.py, from Unitree's G1 tracking recipe in mjlab) on joined
clips (robot/motions.py). A clip plays the role of the operator's command, and some clips fall on purpose. Changes:
  rewards       added: the barrier value (--w-value) and the barrier decay penalty (--w-decay), see barrier.py
  terminations  the three that end an episode when the robot leaves the clip are removed, so the tracker is free to
                disobey a bad command. The 10 s time-out stays.
  events        random velocity kicks are removed

Options of the released tracker:
  --floor-end      end the episode on a forbidden floor contact; start only on clip moments without one, drawn evenly
  --backup         the critic also reads h and w. Without --driver-pay, tracking is paid times 1 - w and the stance times w.
  --switch         a frozen backup policy blended in by the run-time switch (switch.py), from h = --blend-from to 0
  --switch-hold    the switch latches for good at w = 1
  --driver-pay     each step's whole reward times 1 - w, and the episode ends where the held switch takes over
  --margin-weight  the margin charge on ordinary clips, ramping up from h = --margin-from
  --gamma          0.029554 = 1 - exp(-1.5 * 0.02): the safety map's decay rate of 1.5 per second at 50 Hz
  --lag            a loop delay of 0 to 30 ms per robot, drawn at each restart and shown to the critic

Training starts from a tracking policy (--init). Checkpoints, TensorBoard logs and the settings (filter.json) go to
./runs/<run>. See docs/training.md for the full sequence of runs.
"""
import argparse
import glob
import json
import os
import re
from dataclasses import asdict, fields
from pathlib import Path


TRACKING_TERMINATIONS = ("anchor_pos", "anchor_ori", "ee_body_pos")


def newest_checkpoint(log_dir):
  found = [(int(re.search(r"model_(\d+)\.pt$", p).group(1)), p) for p in glob.glob(os.path.join(log_dir, "model_*.pt"))]
  return max(found) if found else (0, None)


def filter_env_cfg(motion, map_path, w_value=1.0, w_decay=1.0, h_scale=0.5, gamma=0.05, d_max=0.05, play=False, floor_end=False,
                   backup=False, blend_from=None, guide="", guide_weight=2.0, guide_sigma2=0.5, driver_pay=False):
  from safe_recovery.robot import g1_ball
  from safe_recovery.tracker import barrier as B
  if blend_from is not None:                   # where the hand-over starts (barrier.BLEND_FROM, read by blend at each call)
    assert blend_from < 0.0
    B.BLEND_FROM = float(blend_from)
  from safe_recovery.tracker.barrier import (BarrierDecay, BarrierValue, floor_touch, gated, metric_decay_broken, metric_decay_broken_inside,
                       metric_h, metric_outside)
  from safe_recovery.robot.motions import MultiMotionCommandCfg
  from mjlab.managers.metrics_manager import MetricsTermCfg
  from mjlab.managers.observation_manager import ObservationTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg

  cfg = g1_ball.ball_tracking_env_cfg(play=play)
  old = cfg.commands["motion"]
  cfg.commands["motion"] = MultiMotionCommandCfg(**{f.name: getattr(old, f.name) for f in fields(old) if f.init})
  cfg.commands["motion"].motion_file = os.path.abspath(motion)
  cfg.events.pop("push_robot", None)
  for k in TRACKING_TERMINATIONS:
    cfg.terminations.pop(k, None)
  if floor_end:
    cfg.terminations["floor_touch"] = TerminationTermCfg(func=floor_touch, time_out=False, params=dict(map_path=map_path))
    cfg.commands["motion"].off_floor_starts = True
    # Starts are drawn evenly. With the floor termination, mjlab's adaptive sampling would pile a large share of all
    # starts onto the few seconds of a fall clip that always end on the floor.
    cfg.commands["motion"].sampling_mode = "uniform"
  gated_names = [k for k in cfg.rewards if k.startswith("motion_")]
  if driver_pay:                               # the whole step's reward times 1 - w (switch.py, switch_in_the_loop)
    assert backup and not guide, "driver pay needs --backup for the critic's inputs, and pays nothing for the stance or guidance"
    # the episode ends where the held switch takes over for good
    cfg.terminations["switch_hold"] = TerminationTermCfg(func=B.switch_hold_end, time_out=False, params=dict(map_path=map_path))
  for k in (() if driver_pay else gated_names):
    r = cfg.rewards[k]
    if backup:                                   # tracking paid times 1 - w
      r.func = B.handed(r.func)
      r.params = dict(r.params, map_path=map_path)
    else:
      r.func = gated(r.func)
      r.params = dict(r.params, map_path=map_path, h_scale=h_scale)
  if backup and not driver_pay:
    rate = cfg.rewards["action_rate_l2"]
    cfg.rewards["backup_contact"] = RewardTermCfg(func=B.backup_contact, weight=1.5, params=dict(map_path=map_path))
    cfg.rewards["backup_rest"] = RewardTermCfg(func=B.backup_rest, weight=1.0, params=dict(map_path=map_path))
    cfg.rewards["backup_catch"] = RewardTermCfg(func=B.backup_catch(rate.func), weight=rate.weight, params=dict(rate.params or {}, map_path=map_path))
  if backup:
    critic = cfg.observations["critic"].terms
    critic["barrier_h"] = ObservationTermCfg(func=B.backup_obs_h, params=dict(map_path=map_path))
    critic["barrier_w"] = ObservationTermCfg(func=B.backup_obs_w, params=dict(map_path=map_path))
  if guide:                                    # guidance toward the frozen backup policy
    assert backup, "the guidance is paid times w: it needs --backup"
    from safe_recovery.tracker.switch import add_guide_obs
    add_guide_obs(cfg)                         # the backup policy's inputs, without noise; the trained networks never read them
    guide = os.path.abspath(guide)
    cfg.rewards["backup_guide"] = RewardTermCfg(func=B.backup_guide, weight=guide_weight,
                                                params=dict(map_path=map_path, checkpoint=guide, sigma2=guide_sigma2))
  cfg.rewards["barrier_value"] = RewardTermCfg(func=BarrierValue, weight=w_value, params=dict(map_path=map_path, h_scale=h_scale))
  cfg.rewards["barrier_decay"] = RewardTermCfg(func=BarrierDecay, weight=-w_decay, params=dict(map_path=map_path, gamma=gamma, d_max=d_max))
  metrics = dict(cfg.metrics or {}) if hasattr(cfg, "metrics") else {}
  for name, fn in (("barrier_h", metric_h), ("barrier_outside", metric_outside), ("decay_broken", metric_decay_broken),
                   ("decay_broken_inside", metric_decay_broken_inside)) + ((("backup_w", B.metric_w), ("stance_contact", B.metric_contact)) if backup else ()):
    metrics[name] = MetricsTermCfg(func=fn, params=dict(map_path=map_path))
  if guide:
    metrics["guide_error"] = MetricsTermCfg(func=B.metric_guide_error, params=dict(map_path=map_path, checkpoint=guide))
  cfg.metrics = metrics
  return cfg, gated_names


def pad_critic(src, dst, extra):
  """Widens a checkpoint's critic by `extra` inputs at the end, so training can go on with them: zero weights in the first
  layer, mean 0 and spread 1 in the input normalizer, and zero optimizer moments."""
  import torch
  c = torch.load(src, map_location="cpu", weights_only=False)
  sd = c["critic_state_dict"]
  w = sd["mlp.0.weight"]
  old = tuple(w.shape)
  sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra, dtype=w.dtype)], 1)
  for k, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
    v = sd[k]
    sd[k] = torch.cat([v, torch.full((v.shape[0], extra), fill, dtype=v.dtype)], 1)
  padded = 0
  for st in c["optimizer_state_dict"]["state"].values():
    for k, v in st.items():
      if torch.is_tensor(v) and tuple(v.shape) == old:
        st[k] = torch.cat([v, torch.zeros(v.shape[0], extra, dtype=v.dtype)], 1)
        padded += 1
  assert padded == 2, f"expected the two Adam moments of the critic's first layer, padded {padded}"
  torch.save(c, dst)
  print(f"{src}: the critic reads {extra} more inputs, started at zero ({old} -> {tuple(sd['mlp.0.weight'].shape)}); saved {dst}", flush=True)
  return dst


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("motion")
  ap.add_argument("--map", required=True)
  ap.add_argument("--init", default="", help="a tracking policy to start from, such as one of tracker/train_base.py")
  ap.add_argument("--run", default="tracker")
  ap.add_argument("--iterations", type=int, default=5000, help="iterations to train in this run")
  ap.add_argument("--envs", type=int, default=4096)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--w-value", type=float, default=1.0)
  ap.add_argument("--w-decay", type=float, default=1.0)
  ap.add_argument("--h-scale", type=float, default=0.5)
  ap.add_argument("--gamma", type=float, default=0.05)
  ap.add_argument("--d-max", type=float, default=0.05)
  ap.add_argument("--resume", action="store_true", help="go on from this run's newest checkpoint")
  ap.add_argument("--floor-end", action="store_true", help="end the episode on a forbidden floor contact; start off the floor only")
  ap.add_argument("--backup", action="store_true", help="the critic reads h and w; without --driver-pay, tracking is paid times 1 - w and the stance times w")
  ap.add_argument("--blend-from", type=float, default=None, help="h where the hand-over starts (w = 0 below, 1 at h = 0); default barrier.BLEND_FROM")
  ap.add_argument("--guide", default="", help="a frozen backup policy: pay w * exp(-mean squared action difference / sigma2) for acting like it")
  ap.add_argument("--guide-weight", type=float, default=2.0)
  ap.add_argument("--guide-sigma2", type=float, default=0.5)
  ap.add_argument("--switch", default="", help="a frozen backup policy the motors are switched to: (1 - w) tracker + w backup (switch.py)")
  ap.add_argument("--switch-latch", action="store_true", help="the switch latches at w = 1 and lets go once the stance is held and the command is upright")
  ap.add_argument("--switch-hold", action="store_true", help="the switch latches at w = 1 for good")
  ap.add_argument("--driver-pay", action="store_true", help="every step's reward times 1 - w, no stance or guidance reward, "
                  "and the episode ends where the held switch takes over")
  ap.add_argument("--margin-weight", type=float, default=0.0, help="weight of the margin charge on the ordinary clips (barrier.margin_charge)")
  ap.add_argument("--margin-from", type=float, default=None, help="h where the margin charge's ramp starts (default barrier.MARGIN_FROM)")
  ap.add_argument("--lag", action="store_true", help="a loop delay of 0 to 30 ms for each robot, drawn at each restart, on the motors' whole "
                  "command (tracker, switch and backup); the critic also reads the delay")
  a = ap.parse_args()
  map_path = os.path.abspath(a.map)
  log_dir = Path("runs").absolute() / a.run
  log_dir.mkdir(parents=True, exist_ok=True)

  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from mjlab.utils.os import dump_yaml
  from mjlab.utils.torch import configure_torch_backends

  g1_ball.register()
  configure_torch_backends()
  cfg, gated_names = filter_env_cfg(a.motion, map_path, a.w_value, a.w_decay, a.h_scale, a.gamma, a.d_max, floor_end=a.floor_end,
                                    backup=a.backup, blend_from=a.blend_from, guide=a.guide, guide_weight=a.guide_weight,
                                    guide_sigma2=a.guide_sigma2, driver_pay=a.driver_pay)
  from safe_recovery.tracker import barrier as B
  if a.driver_pay:
    assert a.switch and a.switch_hold, "driver pay ends the episode where the held switch takes over: it needs --switch and --switch-hold"
  if a.switch:
    assert a.backup, "the switch blends with the backup's w: it needs --backup"
    from safe_recovery.tracker.switch import add_guide_obs
    if "guide" not in cfg.observations:
      add_guide_obs(cfg)
  margin_from = B.MARGIN_FROM if a.margin_from is None else float(a.margin_from)
  if a.margin_weight > 0:
    from mjlab.managers.reward_manager import RewardTermCfg
    assert margin_from < 0.0
    cfg.rewards["margin_charge"] = RewardTermCfg(func=B.margin_charge, weight=-a.margin_weight,
                                                 params=dict(map_path=map_path, motion=os.path.abspath(a.motion), start=margin_from))
  if a.lag:                                    # a delay of 0 to 30 ms per robot; the critic reads it as its last input
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationTermCfg
    from safe_recovery.backup.env import MAX_LAG, obs_lag, resample_lag
    cfg.events["lag"] = EventTermCfg(mode="reset", func=resample_lag, params=dict(max_lag=MAX_LAG))
    cfg.observations["critic"].terms["delay"] = ObservationTermCfg(func=obs_lag)
  agent = load_rl_cfg(g1_ball.TASK)
  cfg.scene.num_envs = a.envs
  cfg.seed = a.seed
  agent.seed = a.seed
  agent.logger = "tensorboard"
  agent.experiment_name = "safe_recovery_tracker"
  agent.run_name = a.run
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  if a.switch:                                 # the motors get (1 - w) tracker + w backup
    from safe_recovery.tracker.switch import switch_in_the_loop
    latch = "hold" if a.switch_hold else ("latch" if a.switch_latch else False)
    switch_in_the_loop(env, os.path.abspath(a.switch), map_path, (B.BLEND_FROM, 0.0, latch), driver_pay=a.driver_pay)
  if a.lag:                                    # inside the action terms, so the delay holds back the blended command
    from safe_recovery.backup.env import MAX_LAG, add_random_latency
    add_random_latency(env.unwrapped, MAX_LAG)
  runner = MjlabOnPolicyRunner(env, asdict(agent), str(log_dir), "cuda:0")
  start = a.init
  if a.resume:
    k, p = newest_checkpoint(str(log_dir))
    start = p or start
  init_json = os.path.join(os.path.dirname(os.path.abspath(start)), "filter.json") if start else ""
  init_backup = bool(init_json) and os.path.exists(init_json) and bool(json.load(open(init_json)).get("backup", False))
  if start and a.backup and not a.resume and not init_backup:   # a checkpoint trained without h and w as critic inputs
    start = pad_critic(start, str(log_dir / "init_padded.pt"), 2)
  init_lag = bool(init_json) and os.path.exists(init_json) and bool(json.load(open(init_json)).get("lag", False))
  if start and a.lag and not a.resume and not init_lag:         # a checkpoint trained without the delay as a critic input
    start = pad_critic(start, str(log_dir / "init_padded_lag.pt"), 1)
  if start:
    runner.load(start)
  done = runner.current_learning_iteration
  json.dump(dict(motion=os.path.abspath(a.motion), map=map_path, init=os.path.abspath(a.init) if a.init else "", started_from=start,
                 w_value=a.w_value, w_decay=a.w_decay, h_scale=a.h_scale, gamma=a.gamma, d_max=a.d_max, envs=a.envs, seed=a.seed,
                 gated=gated_names, removed_terminations=list(TRACKING_TERMINATIONS), removed_events=["push_robot"],
                 floor_end=bool(a.floor_end), backup=bool(a.backup), blend_from=B.BLEND_FROM,
                 guide=os.path.abspath(a.guide) if a.guide else "", guide_weight=a.guide_weight if a.guide else 0.0,
                 guide_sigma2=a.guide_sigma2 if a.guide else 0.0, switch=os.path.abspath(a.switch) if a.switch else "",
                 switch_latch="hold" if a.switch_hold else bool(a.switch_latch), driver_pay=bool(a.driver_pay),
                 margin_weight=a.margin_weight, margin_from=margin_from, lag=bool(a.lag)),
            open(log_dir / "filter.json", "w"), indent=1)
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent))
  print(f"{a.run}: {a.envs} robots, from {start or 'scratch'} (iteration {done}), {a.iterations} iterations, "
        f"map {map_path}, gated {gated_names}, logs in {log_dir}", flush=True)
  runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
