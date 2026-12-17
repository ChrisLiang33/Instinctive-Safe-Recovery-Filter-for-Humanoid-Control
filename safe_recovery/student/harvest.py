"""Records rollouts of the teacher, as training and test data for student/supervised_h.py.

The frozen teacher (tracker, safety map, backup policy; blend from h = --blend to 0, held latch) drives every robot.
Before each step this saves what the robot's own sensors read, without noise (gyro, joint angles and speeds, last
action, gravity direction, pelvis accelerometer), and what the teacher knows from the full state: the map's h, the blend
weight w and the latch.

    python -m safe_recovery.student.harvest <joined.npz> --map <map.pt> --driver <tracker.pt> --backup <backup.pt> \
        --mode clips --robots 1024 --seconds 10 --seed 11 --dr --out <out.npz>

--mode clips  robots start at random moments of the joined clips and run for --seconds. Half of them get one push on the
              torso: 100 to 350 N for 0.2 s in any horizontal direction, from 1 s after the start to 2 s before the end.
--mode hard   the squats, lunges, jumps and falls of evaluation/hard_commands.py, 4 s each, no pushes.

--dr draws the randomization of add_dr once per robot. student/train.py and evaluation/clips.py use the same function:
  delay     0 to 30 ms between a command and the motors acting on it
  grip      friction of the soles and the hand balls, 0.4 to 1.0
  mass      a point mass on the torso that brings the robot to 33 to 37 kg in all (33.34 kg as modelled)
  CoM       the torso's centre of mass moved by up to 5 cm on each axis
  strength  every motor's peak torque times 0.85 to 1.0. The low end covers a knee rated 120 N m against the model's 139
  gains     the PD stiffness and damping times 0.9 to 1.1

Set MUJOCO_GL=egl on a machine without a display.
"""
import argparse
import math

import numpy as np

NOMINAL_KG = 33.341142                          # the modelled robot's total mass
TOTAL_KG = (33.0, 37.0)
TORSO_COM = 0.05                                # m
STRENGTH = (0.85, 1.0)
GAINS = (0.9, 1.1)
PUSH_N = (100.0, 350.0)                         # N
PUSH_S = 0.2                                    # s
PUSH_SHARE = 0.5


def strength(env, env_ids, scale_range):
  """Scales every motor's peak torque by one number per robot. The stall torque and the torque cap scale together, so
  the torque-speed line keeps its shape."""
  import torch
  ent = env.scene["robot"]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  s = torch.empty(len(env_ids), 1, device=env.device).uniform_(*scale_range)
  for act in ent.actuators:
    a = getattr(act, "base_actuator", act)
    a.force_limit[env_ids] = a.default_force_limit[env_ids] * s
    a.saturation_effort[env_ids] = float(a.cfg.saturation_effort) * s
  if getattr(env, "_srf_strength", None) is None:
    env._srf_strength = torch.ones(env.num_envs, device=env.device)
  env._srf_strength[env_ids] = s.squeeze(-1)


def add_dr(cfg):
  """Adds the randomization listed above to an environment config. The delay also needs add_random_latency
  (backup/env.py) once the environment is built."""
  from mjlab.envs.mdp import dr
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from safe_recovery.backup.env import GRIP, GRIP_GEOMS, MAX_LAG, resample_lag
  cfg.events["lag"] = EventTermCfg(mode="reset", func=resample_lag, params=dict(max_lag=MAX_LAG))
  cfg.events["grip"] = EventTermCfg(mode="reset", func=dr.geom_friction, params=dict(
      asset_cfg=SceneEntityCfg("robot", geom_names=GRIP_GEOMS), operation="abs", ranges=GRIP, shared_random=True))
  cfg.events["mass"] = EventTermCfg(mode="reset", func=dr.body_mass, params=dict(
      asset_cfg=SceneEntityCfg("robot", body_names=("torso_link",)), operation="add",
      ranges=(TOTAL_KG[0] - NOMINAL_KG, TOTAL_KG[1] - NOMINAL_KG)))
  cfg.events["com"] = EventTermCfg(mode="reset", func=dr.body_com_offset, params=dict(
      asset_cfg=SceneEntityCfg("robot", body_names=("torso_link",)), operation="add",
      ranges={0: (-TORSO_COM, TORSO_COM), 1: (-TORSO_COM, TORSO_COM), 2: (-TORSO_COM, TORSO_COM)}))
  cfg.events["strength"] = EventTermCfg(mode="reset", func=strength, params=dict(scale_range=STRENGTH))
  cfg.events["gains"] = EventTermCfg(mode="reset", func=dr.pd_gains, params=dict(
      asset_cfg=SceneEntityCfg("robot"), kp_range=GAINS, kd_range=GAINS, operation="scale"))


def run(a):
  """Runs the teacher and returns the record: per robot and tick, plus each robot's start, push and randomization."""
  from dataclasses import asdict

  import torch
  from safe_recovery.robot import g1_ball
  from safe_recovery.tracker.barrier import MapInSim
  from safe_recovery.evaluation.clips import clip_touch_soon
  from safe_recovery.safety_map.floor_gap import FloorGap
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from safe_recovery.evaluation.lunge_push import push
  from safe_recovery.tracker.switch import Switch, add_guide_obs
  from safe_recovery.tracker.train import filter_env_cfg
  cfg, _ = filter_env_cfg(a.motion, a.map)
  add_guide_obs(cfg)
  cmd = cfg.commands["motion"]
  cmd.hold_at_end = True
  cmd.sampling_mode = "uniform"
  cfg.terminations.pop("floor_touch", None)
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  if a.dr:
    add_dr(cfg)
  agent = load_rl_cfg(g1_ball.TASK)
  frames = kinds = notes = None
  if a.mode == "hard":
    import copy
    from safe_recovery.evaluation.hard_commands import SECONDS, events
    pc = copy.deepcopy(cfg)
    pc.scene.num_envs = 1
    probe = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=pc, device="cuda:0"), clip_actions=agent.clip_actions)
    frames, kinds, notes = events(a.motion, list(probe.unwrapped.scene["robot"].body_names), 96)
    probe.close()
    n, seconds = len(frames), SECONDS
  else:
    n, seconds = a.robots, a.seconds
  cfg.scene.num_envs = n
  cfg.seed = a.seed
  cfg.episode_length_s = seconds + 10.0
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device="cuda:0")
  runner.load(a.driver, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  base = env.unwrapped
  policy = Switch(base, runner.get_inference_policy(device="cuda:0"), a.backup, a.map, (a.blend, 0.0, "hold"))
  if a.dr:
    from safe_recovery.backup.env import MAX_LAG, add_random_latency
    add_random_latency(base, MAX_LAG)
  command = base.command_manager.get_term("motion")
  if frames is not None:
    FR = torch.as_tensor(frames, dtype=torch.long, device=base.device)

    def fixed(env_ids):
      command.time_steps[env_ids] = FR[env_ids]
    command._uniform_sampling = fixed
  ent = base.scene["robot"]
  mis = MapInSim(base, a.map)
  fg = FloorGap(ent.body_names, base.device)
  dt = base.step_dt
  steps = int(round(seconds / dt))
  g = torch.Generator(device="cpu").manual_seed(a.seed)
  pushed = (torch.rand(n, generator=g) < PUSH_SHARE) & torch.tensor(a.mode == "clips")
  k_push = (torch.rand(n, generator=g) * (seconds - 3.0) + 1.0).div(dt).long()
  size = torch.rand(n, generator=g) * (PUSH_N[1] - PUSH_N[0]) + PUSH_N[0]
  ang = torch.rand(n, generator=g) * 2 * math.pi
  pushed, k_push, size, ang = (t.to(base.device) for t in (pushed, k_push, size, ang))
  dur = int(round(PUSH_S / dt))
  names = [str(c) for c in np.load(a.motion)["clip_names"]]
  fall_clip = torch.tensor([c.startswith("fallAndGetUp") for c in names], device=base.device)
  rec = {k: [] for k in ("sense", "acc", "h", "w", "latched", "z", "len")}
  with torch.inference_mode():
    env.reset()
    if frames is not None:
      assert bool((command.time_steps == FR).all()), "the start moments did not take"
    obs = env.get_observations()
    start = command.time_steps.clone().cpu().numpy()
    clip = command.clip_index.clone()
    gap0 = fg.of_entity(ent).clone()
    mass = base.sim.model.body_mass[:, ent.data.indexing.body_ids].sum(-1).float().expand(n).clone()
    for k in range(steps):
      on = pushed & (k >= k_push) & (k < k_push + dur)
      f = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1) * size[:, None]
      push(base, torch.where(on[:, None], f, torch.zeros_like(f)))
      rec["sense"].append(obs["guide"].clone())
      rec["acc"].append(base.scene["robot/imu_lin_acc"].data.clone())     # optional input of supervised_h.py (--acc)
      rec["h"].append(mis.h().clone())
      rec["z"].append(ent.data.root_link_pose_w[:, 2].clone())
      rec["len"].append(base.episode_length_buf.clone())
      act = policy(obs)
      rec["w"].append(policy.w.clone())
      rec["latched"].append(policy.latched.clone())
      obs, _, _, _ = env.step(act)
  ln = torch.stack(rec["len"], 1)
  assert bool((ln[:, 1:] == ln[:, :-1] + 1).all()), "a robot restarted during its run"
  c = lambda t: t.cpu().numpy()  # noqa: E731
  out = dict(sense=torch.stack(rec["sense"], 1).float().cpu().numpy(), acc=torch.stack(rec["acc"], 1).float().cpu().numpy(),
             h=c(torch.stack(rec["h"], 1).float()), w=c(torch.stack(rec["w"], 1).float()),
             latched=c(torch.stack(rec["latched"], 1)), z=c(torch.stack(rec["z"], 1).float()),
             start=start, fall=c(fall_clip[clip]), gap0=c(gap0), pushed=c(pushed), k_push=c(k_push), push_n=c(size),
             push_ang=c(ang), mass=c(mass), dt=np.array([dt]), blend=np.array([a.blend]), dr=np.array([bool(a.dr)]),
             guide_terms=np.array(list(base.observation_manager.active_terms["guide"])),
             guide_dims=np.array([int(np.prod(d)) for d in base.observation_manager.group_obs_term_dim["guide"]]))
  if a.dr:
    out["lag"] = c(base._srf_lag)
    out["strength"] = c(base._srf_strength)
    from safe_recovery.backup.env import _grip_geom
    out["grip"] = c(base.sim.model.geom_friction[:, _grip_geom(base), 0].float().expand(n))
  out["soon"] = clip_touch_soon(a.motion, ent.body_names)[start]
  if frames is not None:
    out.update(frames=np.asarray(frames), kinds=np.asarray(kinds), notes=np.asarray(notes))
  env.close()
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("--map", required=True, help="the safety map")
  ap.add_argument("--driver", required=True, help="the tracker's checkpoint")
  ap.add_argument("--backup", required=True, help="the backup policy's checkpoint")
  ap.add_argument("--blend", type=float, default=-0.03, help="h where the teacher starts to blend in the backup")
  ap.add_argument("--mode", choices=("clips", "hard"), default="clips")
  ap.add_argument("--robots", type=int, default=1024)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--seed", type=int, default=11)
  ap.add_argument("--dr", action="store_true", help="randomize each robot (add_dr)")
  ap.add_argument("--out", required=True)
  a = ap.parse_args()
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  out = run(a)
  np.savez(a.out, **out)
  n, T = out["h"].shape
  lat = out["latched"].any(1)
  print(f"{a.out}: {n} robots x {T} ticks, mode {a.mode}, dr {bool(a.dr)}, blend {a.blend:+.4g}; latched {100 * lat.mean():.1f}%, "
        f"fall clips {100 * out['fall'].mean():.1f}%, pushed {100 * out['pushed'].mean():.1f}%; mass {out['mass'].min():.2f} to "
        f"{out['mass'].max():.2f} kg" + (f"; delay {out['lag'].min() * 5} to {out['lag'].max() * 5} ms, strength "
        f"{out['strength'].min():.3f} to {out['strength'].max():.3f}, grip {out['grip'].min():.2f} to {out['grip'].max():.2f}" if a.dr else ""))


if __name__ == "__main__":
  main()
