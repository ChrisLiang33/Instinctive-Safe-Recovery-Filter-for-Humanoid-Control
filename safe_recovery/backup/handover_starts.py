"""Collects the states for env.py's hand starts: a walking robot is pushed in mid-step and the switch hands it over.

Each robot follows a walking clip with the tracker behind the run-time switch (tracker/switch.py). The switch blends to
the backup over h in (-0.025, 0) and latches once h reaches 0. The robot's state at the latch is saved.

  starts     walk clip moments, every 0.1 s, where the pelvis stays at 0.7 m or higher for the next --seconds and moves
             at 0.3 m/s or faster from 1 to 2 s on. Moments within 2 x --test-seconds of a start of the push test
             (evaluation/pushes.py, find_starts with --test-starts per kind) are left out to keep that test unseen.
  push       --forces N on the torso for 0.2 s, level, in any direction. It starts at the first step after 1 s with one
             sole on the floor and the other 3 cm or higher, or at 3 s if none came.
  delay      a loop delay of --lag-ms per robot, in whole 5 ms steps (env.py, add_random_latency)
Start, force, direction and delay are drawn evenly. The batches take the maps in turn.

Kept are the robots that latch with no forbidden contact before it. The bank holds, per state: state (59, as in
plan_starts.py), last_action (the blended action sent last), backlog (joint targets still in the delay queue, oldest
first), lag (physics steps), push_force (world frame, N) and push_left (control steps the push still lasts). For the
record also the push, its timing, whether the latch came before it (pre), and whether the backup then kept the robot
free of forbidden contact to the end (backup_caught).

Usage:
    python -m safe_recovery.backup.handover_starts joined.npz --maps map.pt --tracker tracker.pt --backup b.pt --out hand.npz
"""
import argparse
import os


def candidates(motion, seconds, test_starts, test_seconds):
  """Frames of the joined clips where a robot may start, and the push test's start frames that were kept clear."""
  import numpy as np
  from safe_recovery.evaluation.pushes import find_starts
  d = np.load(motion)
  fps = float(d["fps"][0])
  names = [str(c) for c in d["clip_names"]]
  clip, end = d["frame_clip"], d["frame_end"]
  v = np.linalg.norm(d["body_lin_vel_w"][:, 0, :2], axis=-1)
  z = d["body_pos_w"][:, 0, 2]
  span, a, b = int(round(seconds * fps)), int(round(1.0 * fps)), int(round(2.0 * fps))
  pick, _, _, _ = find_starts(motion, test_starts, test_seconds)
  test = np.array(pick["straight"] + pick["turning"])
  gap = int(round(2 * test_seconds * fps))
  out = []
  for f in range(0, len(clip) - span, int(round(0.1 * fps))):
    if not names[clip[f]].startswith("walk") or f + span + int(0.5 * fps) >= end[f] or z[f:f + span].min() < 0.7:
      continue
    if v[f + a:f + b].mean() < 0.3:
      continue
    near = test[(clip[test] == clip[f]) & (np.abs(test - f) <= gap)]
    if len(near):
      continue
    out.append(f)
  return np.array(out), test


def batch(a, motion, map_path, frames, forces, angles, lags):
  """Simulates one robot per entry of frames, forces (N), angles (rad from the heading) and lags (physics steps).
  Returns the state recorded at each robot's latch and the control steps of its push, first forbidden contact and latch
  (k_push, k_touch, k_latch; -1 if it never happened)."""
  import numpy as np
  import torch
  from safe_recovery.robot import g1_ball
  from dataclasses import asdict
  from safe_recovery.tracker.barrier import STANCE_NEAR
  from safe_recovery.safety_map.floor_gap import FloorGap
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from safe_recovery.evaluation.lunge_push import push
  from safe_recovery.tracker.switch import Switch, add_guide_obs, parse
  from safe_recovery.tracker.train import filter_env_cfg
  from safe_recovery.backup.env import MAX_LAG, add_random_latency
  from safe_recovery.tracker.barrier import StanceParts
  sw = parse(f"switch:{a.tracker}+{a.backup}@-0.025:0!hold")
  n = len(frames)
  cfg, _ = filter_env_cfg(motion, map_path, play=True)
  add_guide_obs(cfg)
  cmd = cfg.commands["motion"]
  cmd.hold_at_end = True
  cmd.sampling_mode = "uniform"
  cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = {}, {}, (0.0, 0.0)
  cfg.terminations.pop("floor_touch", None)
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  cfg.scene.num_envs = n
  cfg.seed = a.seed
  cfg.episode_length_s = a.seconds + 10.0
  agent = load_rl_cfg(g1_ball.TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device="cuda:0")
  runner.load(sw[0], load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = Switch(env.unwrapped, runner.get_inference_policy(device="cuda:0"), sw[1], map_path, sw[2])
  base = env.unwrapped
  add_random_latency(base, MAX_LAG)
  base._srf_lag[:] = torch.as_tensor(lags, dtype=torch.long, device=base.device)
  command = base.command_manager.get_term("motion")
  FR = torch.as_tensor(frames, dtype=torch.long, device=base.device)

  def fixed(env_ids):
    command.time_steps[env_ids] = FR[env_ids]
  command._uniform_sampling = fixed
  ent = base.scene["robot"]
  fg = FloorGap(ent.body_names, base.device)
  sp = StanceParts(ent.body_names, base.device)
  dt = base.step_dt
  F = torch.as_tensor(forces, dtype=torch.float32, device=base.device)
  ANG = torch.as_tensor(angles, dtype=torch.float32, device=base.device)
  dur, warm, late = int(round(0.2 / dt)), int(round(1.0 / dt)), int(round(3.0 / dt))
  none = torch.full((n,), -1, dtype=torch.long, device=base.device)
  k_push, k_touch, k_latch = none.clone(), none.clone(), none.clone()
  vec = torch.zeros(n, 3, device=base.device)
  rec = dict(state=torch.zeros(n, 59, device=base.device), last_action=torch.zeros(n, 23, device=base.device),
             backlog=torch.zeros(n, MAX_LAG + 1, 23, device=base.device), push_force=torch.zeros(n, 3, device=base.device),
             push_left=torch.zeros(n, dtype=torch.long, device=base.device))
  touched_before = torch.zeros(n, dtype=torch.bool, device=base.device)
  with torch.inference_mode():
    env.reset()
    assert bool((command.time_steps == FR).all()), "the start moments did not take"
    obs = env.get_observations()
    for k in range(int(round(a.seconds / dt))):
      if k >= warm:
        hts = sp.heights(ent)[:, :2]
        single = (hts.min(-1).values <= STANCE_NEAR) & (hts.max(-1).values >= 0.03)
        go = (k_push < 0) & (single | (k >= late))
        if bool(go.any()):
          q = ent.data.root_link_pose_w[:, 3:7]
          w_, x_, y_, z_ = q.unbind(-1)
          yaw = torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_)) + ANG
          d = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
          vec = torch.where(go[:, None], d, vec)
          k_push = torch.where(go, torch.full_like(k_push, k), k_push)
      acting = (k_push >= 0) & (k - k_push < dur)
      push(base, torch.where(acting[:, None], F[:, None] * vec, torch.zeros_like(vec)))
      act = policy(obs)
      lat = policy.latched if policy.latched is not None else (policy.w >= 1)
      new = lat & (k_latch < 0)
      if bool(new.any()) and getattr(base, "_srf_queue", None) is not None:
        # the state in which the switch latched, before this step's action acts (the queue exists after the first step)
        s = torch.cat([ent.data.root_link_pose_w, ent.data.root_link_vel_w, ent.data.joint_pos, ent.data.joint_vel], -1).clone()
        s[:, :3] -= base.scene.env_origins
        left = torch.where(acting, dur - (k - k_push), torch.zeros_like(k_push))
        for key, val in (("state", s), ("last_action", base.action_manager.action), ("backlog", base._srf_queue.transpose(0, 1)),
                         ("push_force", torch.where(acting[:, None], F[:, None] * vec, torch.zeros_like(vec))), ("push_left", left)):
          rec[key] = torch.where(new.view(-1, *([1] * (val.dim() - 1))), val, rec[key])
        touched_before |= new & (k_touch >= 0)
        k_latch = torch.where(new, torch.full_like(k_latch, k), k_latch)
      obs, _, _, _ = env.step(act)
      on = fg(ent.data.body_link_pose_w[..., :3], ent.data.body_link_pose_w[..., 3:7]).max(-1).values <= 0
      k_touch = torch.where(on & (k_touch < 0), torch.full_like(k_touch, k + 1), k_touch)
  env.close()
  c = lambda t: t.cpu().numpy()  # noqa: E731
  out = {k: c(v) for k, v in rec.items()}
  out.update(k_push=c(k_push), k_touch=c(k_touch), k_latch=c(k_latch), touched_before=c(touched_before), joints=np.array(list(ent.joint_names)))
  return out


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser(description="Collects the states in which the switch hands a pushed robot to the backup policy.")
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("--maps", required=True, help="comma-separated safety maps, taken in turn by the batches")
  ap.add_argument("--tracker", required=True, help="the tracker's checkpoint")
  ap.add_argument("--backup", required=True, help="the backup policy's checkpoint")
  ap.add_argument("--out", required=True, help="the bank to write (.npz)")
  ap.add_argument("--batches", type=int, default=8)
  ap.add_argument("--robots", type=int, default=4096, help="robots per batch")
  ap.add_argument("--forces", default="150:350", help="LOW:HIGH, the push in N")
  ap.add_argument("--lag-ms", default="0:30", help="LOW:HIGH, the loop delay in ms, in steps of 5")
  ap.add_argument("--seconds", type=float, default=4.0, help="length of each run")
  ap.add_argument("--test-starts", type=int, default=24, help="--starts of the push test to keep clear of (evaluation/pushes.py)")
  ap.add_argument("--test-seconds", type=float, default=5.0, help="--seconds of that push test")
  ap.add_argument("--seed", type=int, default=51)
  a = ap.parse_args()
  import numpy as np
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  maps = [os.path.abspath(m) for m in a.maps.split(",")]
  cand, test = candidates(a.motion, a.seconds, a.test_starts, a.test_seconds)
  f_lo, f_hi = (float(x) for x in a.forces.split(":"))
  l_lo, l_hi = (int(round(float(x) / 5.0)) for x in a.lag_ms.split(":"))
  print(f"hand-over states: {len(cand)} walk moments ({len(test)} test starts kept {2 * a.test_seconds:.0f} s away); {a.batches} batches of "
        f"{a.robots}; pushes {f_lo:.0f} to {f_hi:.0f} N in any direction for 0.2 s; delay {l_lo * 5} to {l_hi * 5} ms; maps {maps}", flush=True)
  rng = np.random.default_rng(a.seed)
  parts = []
  for b in range(a.batches):
    m = maps[b % len(maps)]
    frames = rng.choice(cand, a.robots)
    forces = rng.uniform(f_lo, f_hi, a.robots)
    angles = rng.uniform(0.0, 2 * np.pi, a.robots)
    lags = rng.integers(l_lo, l_hi + 1, a.robots)
    a.seed += 1
    r = batch(a, a.motion, m, frames, forces, angles, lags)
    keep = (r["k_latch"] >= 0) & ~r["touched_before"]
    pre = r["k_latch"] < np.where(r["k_push"] >= 0, r["k_push"], 10 ** 9)
    caught = keep & (r["k_touch"] < 0)
    print(f"batch {b + 1} ({os.path.basename(os.path.dirname(m))}): latched {np.mean(r['k_latch'] >= 0):.3f}, touched before the latch "
          f"{np.mean(r['touched_before']):.3f}, kept {int(keep.sum())} (before the push {int((keep & pre).sum())}); of the kept, the backup keeps "
          f"off the floor {caught[keep].mean():.3f}; push left at the latch {np.mean(r['push_left'][keep] > 0):.3f}", flush=True)
    parts.append(dict(state=r["state"][keep], last_action=r["last_action"][keep], backlog=r["backlog"][keep], lag=lags[keep],
                      push_force=r["push_force"][keep], push_left=r["push_left"][keep], force=forces[keep], angle=angles[keep],
                      frame=frames[keep], pre=pre[keep], k_push=r["k_push"][keep], k_latch=r["k_latch"][keep],
                      backup_caught=caught[keep], map=np.full(int(keep.sum()), b % len(maps))))
    joints = r["joints"]
  out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
  for k in ("state", "last_action", "backlog", "push_force"):
    out[k] = out[k].astype(np.float32)
  np.savez_compressed(a.out, joints=joints, maps=np.array(maps), test_frames=test, **out)
  n = len(out["state"])
  print(f"saved {a.out}: {n} hand-over states; before the push {out['pre'].mean():.3f}; the backup kept off the floor {out['backup_caught'].mean():.3f}; "
        f"pelvis {np.percentile(out['state'][:, 2], 5):.2f} to {np.percentile(out['state'][:, 2], 95):.2f} m (5 to 95%)", flush=True)
  for lo in range(0, l_hi + 1):
    s = out["lag"] == lo
    if s.any():
      print(f"  delay {lo * 5} ms: {int(s.sum())} states, the backup kept off the floor {out['backup_caught'][s].mean():.3f}", flush=True)


if __name__ == "__main__":
  main()
