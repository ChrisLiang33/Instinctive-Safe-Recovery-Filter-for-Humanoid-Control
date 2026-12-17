"""The lunge push test: the robot holds a deep lunge as its command and gets one backward push on the torso, from weak
to strong, one robot per push size, for each controller.

    python -m safe_recovery.evaluation.lunge_push <lunge.npz> --map <map.pt> --forces 0:600:20 \
        --name teacher "switch:<tracker.pt>+<backup.pt>@-0.03:0!hold"

<lunge.npz> is a motion file in the tracking task's format whose frames all hold the same lunge pose. A controller is a
checkpoint alone or a switch spec (tracker/switch.py). The student is not supported here.

Every robot starts on the pose. At --at s a force acts on the torso link, at its centre of mass, for --for s: backward
along the pelvis's heading at that moment and level with the floor. There is no other disturbance and no sensor noise.

Printed per push size: the first forbidden touch, the largest h after the push begins, for a switch the moments w first
rises above 0 and the latch closes (with h and the centre of mass speed there), and whether the robot ends held in the
three-point stance (the last 1 s, centre of mass under 0.2 m/s). A forbidden touch means anything on the floor other
than the soles and one hand's ball, so both balls at once count too.

evaluation/pushes.py and the student's training use push() from here.
"""
import argparse
import os

TRACKING_TERMINATIONS = ("anchor_pos", "anchor_ori", "ee_body_pos")
PUSH_BODY = "torso_link"


def backward(base):
  """The unit vector backward along each robot's pelvis heading, level with the floor."""
  import torch
  q = base.scene["robot"].data.root_link_pose_w[:, 3:7]
  w, x, y, z = q.unbind(-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  return torch.stack([-torch.cos(yaw), -torch.sin(yaw), torch.zeros_like(yaw)], -1)


def heading_dir(base, name):
  """The unit vector forward, backward, left or right of each robot's pelvis heading, level with the floor."""
  import torch
  back = backward(base)
  left = torch.stack([back[:, 1], -back[:, 0], back[:, 2]], -1)      # forward = -back; left = z x forward
  return {"forward": -back, "backward": back, "left": left, "right": -left}[name]


def push(base, force):
  """Applies force (robots, 3), N, world frame, to the torso link from now on. Zeros stop it."""
  import torch
  ent = base.scene["robot"]
  i = list(ent.body_names).index(PUSH_BODY)
  ent.write_external_wrench_to_sim(force[:, None, :], torch.zeros_like(force)[:, None, :], body_ids=[i])


def make(spec, map_path, motion, n, seconds, seed=3, render=False):
  """Builds n robots that all start at the motion's first frame. Returns (env, base env, policy,
  parsed switch or None)."""
  from dataclasses import asdict

  from safe_recovery.robot import g1_ball
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
  from safe_recovery.backup.stance_env import is_stance, stance_obs
  from safe_recovery.tracker.switch import Switch, add_guide_obs, parse
  sw = parse(spec)
  checkpoint = sw[0] if sw else spec
  cfg = g1_ball.ball_tracking_env_cfg(play=True)
  if sw:
    add_guide_obs(cfg)
  elif is_stance(checkpoint):
    stance_obs(cfg, play=True)
  agent = load_rl_cfg(g1_ball.TASK)
  cfg.scene.num_envs = n
  cfg.seed = seed
  cfg.episode_length_s = seconds + 5.0
  cmd = cfg.commands["motion"]
  cmd.motion_file = motion
  cmd.sampling_mode = "start"
  cmd.joint_position_range = (0.0, 0.0)
  if render:
    cfg.viewer.height, cfg.viewer.width = 480, 720
    cmd.debug_vis = True
    cmd.viz.mode = "ghost"
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  for name in TRACKING_TERMINATIONS:
    cfg.terminations.pop(name, None)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array" if render else None), clip_actions=agent.clip_actions)
  runner = (load_runner_cls(g1_ball.TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cuda:0")
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  base = env.unwrapped
  if sw:
    policy = Switch(base, policy, sw[1], map_path, sw[2])
  return env, base, policy, sw


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("motion", help="the held lunge, a motion file")
  ap.add_argument("controllers", nargs="+", help="a checkpoint or a switch:... spec")
  ap.add_argument("--map", required=True, help="the safety map")
  ap.add_argument("--at", type=float, default=1.5, help="when the push starts, s")
  ap.add_argument("--for", dest="dur", type=float, default=0.2, help="how long the push lasts, s")
  ap.add_argument("--forces", default="0:600:20", help="first:last:step, N")
  ap.add_argument("--seconds", type=float, default=6.0)
  ap.add_argument("--name", action="append", default=[], help="a short name per controller, in order")
  a = ap.parse_args()

  import numpy as np
  import torch
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  from safe_recovery.tracker.barrier import STANCE_NEAR, MapInSim, StanceParts
  from safe_recovery.safety_map.floor_gap import FloorGap

  g1_ball.register()
  lo, hi, st = (float(v) for v in a.forces.split(":"))
  forces = np.arange(lo, hi + 0.5 * st, st)
  n = len(forces)
  names = a.name + [os.path.basename(c)[:24] for c in a.controllers[len(a.name):]]
  results = []
  for spec, name in zip(a.controllers, names):
    env, base, policy, sw = make(spec, a.map, a.motion, n, a.seconds)
    mis = MapInSim(base, a.map)
    ent = base.scene["robot"]
    fg = FloorGap(ent.body_names, base.device)
    sp = StanceParts(ent.body_names, base.device)
    mass = float(base.sim.mj_model.body_mass.sum())
    dt = base.step_dt
    k0, k1 = int(round(a.at / dt)), int(round((a.at + a.dur) / dt))
    F = torch.as_tensor(forces, dtype=torch.float32, device=base.device)
    inf = torch.full((n,), float("inf"), device=base.device)
    t_touch, t_on, t_latch = inf.clone(), inf.clone(), inf.clone()
    h_on, v_on, h_latch, v_latch = (torch.full((n,), float("nan"), device=base.device) for _ in range(4))
    h_before = torch.full((n,), -float("inf"), device=base.device)
    h_max_after = torch.full((n,), -float("inf"), device=base.device)
    stance_last = torch.zeros(n, dtype=torch.long, device=base.device)
    steps = int(round(a.seconds / dt))
    direction = None
    with torch.inference_mode():
      obs = env.get_observations()
      for k in range(steps):
        if k == k0:
          direction = backward(base)
        if k0 <= k < k1:
          push(base, F[:, None] * direction)
        elif k == k1:
          push(base, torch.zeros(n, 3, device=base.device))
        obs, _, _, _ = env.step(policy(obs))
        t = (k + 1) * dt
        h = mis.h()
        if k < k0:
          h_before = torch.maximum(h_before, h)
        else:
          h_max_after = torch.maximum(h_max_after, h)
        on = fg(ent.data.body_link_pose_w[..., :3], ent.data.body_link_pose_w[..., 3:7]).max(-1).values <= 0
        t_touch = torch.where(on & torch.isinf(t_touch), torch.full_like(t_touch, t), t_touch)
        pts = sp.heights(ent)
        stance = (pts[:, 0] <= STANCE_NEAR) & (pts[:, 1] <= STANCE_NEAR) & (pts[:, 2:].min(-1).values <= STANCE_NEAR)
        stance_last = torch.where(stance, stance_last + 1, torch.zeros_like(stance_last))
        if sw:
          w = policy.w
          hw, vw = policy.mis._h, policy.mis._f[:, 3:6].norm(dim=-1)   # at the state w was computed from
          first_on = (w > 0) & torch.isinf(t_on)
          t_on = torch.where(first_on, torch.full_like(t_on, k * dt), t_on)
          h_on, v_on = torch.where(first_on, hw, h_on), torch.where(first_on, vw, v_on)
          lat = policy.latched if policy.latched is not None else (w >= 1)
          first_lat = lat & torch.isinf(t_latch)
          t_latch = torch.where(first_lat, torch.full_like(t_latch, k * dt), t_latch)
          h_latch, v_latch = torch.where(first_lat, hw, h_latch), torch.where(first_lat, vw, v_latch)
      speed_end = mis._f[:, 3:6].norm(dim=-1)
    held = (stance_last >= int(round(1.0 / dt))) & (speed_end < 0.2) & torch.isinf(t_touch)
    results.append(dict(name=name, switch=bool(sw), t_touch=t_touch.cpu().numpy(), t_on=t_on.cpu().numpy(), t_latch=t_latch.cpu().numpy(),
                        h_on=h_on.cpu().numpy(), v_on=v_on.cpu().numpy(), h_latch=h_latch.cpu().numpy(), v_latch=v_latch.cpu().numpy(),
                        h_before=h_before.cpu().numpy(), h_after=h_max_after.cpu().numpy(), held=held.cpu().numpy(), z_end=ent.data.root_link_pose_w[:, 2].cpu().numpy()))
    env.close()
  print(f"push test: {os.path.basename(a.motion)}, the push at {a.at:.2f} s for {a.dur:.2f} s on the {PUSH_BODY}, backward; robot mass {mass:.1f} kg; "
        f"times from the start; a simulation")
  print("largest map h before the push, per controller: " + ", ".join(f"{r['name']} {r['h_before'].max():+.3f}" for r in results))
  head = f"{'push N':>7s} {'N s':>5s} {'dv m/s':>6s}"
  for r in results:
    head += f" | {r['name']:>22s}: touch    h max  " + ("w on (h, m/s)          latch (h, m/s)          " if r["switch"] else "") + "held  pelvis"
  print(head)
  for i, fN in enumerate(forces):
    row = f"{fN:7.0f} {fN * a.dur:5.1f} {fN * a.dur / mass:6.2f}"
    for r in results:
      tt = r["t_touch"][i]
      row += f" | {'':>22s}  {('%5.2f s' % tt) if np.isfinite(tt) else '   none'} {r['h_after'][i]:+7.3f}  "
      if r["switch"]:
        to, tl = r["t_on"][i], r["t_latch"][i]
        row += (f"{to:5.2f} s ({r['h_on'][i]:+.3f}, {r['v_on'][i]:.2f})  " if np.isfinite(to) else f"{'never':22s}  ")
        row += (f"{tl:5.2f} s ({r['h_latch'][i]:+.3f}, {r['v_latch'][i]:.2f})  " if np.isfinite(tl) else f"{'never':22s}  ")
      row += f"{'yes' if r['held'][i] else 'no ':>4s}  {r['z_end'][i]:.2f} m"
    print(row)
  for r in results:
    fell = np.isfinite(r["t_touch"])
    print(f"{r['name']}: a forbidden touch from {forces[fell].min():.0f} N" if fell.any() else f"{r['name']}: no forbidden touch up to {forces.max():.0f} N",
          end="")
    print(f"; no touch on {int((~fell).sum())} of {n} push sizes" + (f"; latched on {int(np.isfinite(r['t_latch']).sum())}, held the stance on {int(r['held'].sum())}" if r["switch"] else ""))


if __name__ == "__main__":
  main()
