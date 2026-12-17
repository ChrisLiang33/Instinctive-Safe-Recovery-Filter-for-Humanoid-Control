"""The hard-command test: does a controller follow squats, lunges and jumps, how often does the switch raise a false
alarm on them, and does it catch commanded falls?

    python -m safe_recovery.evaluation.hard_commands <joined.npz> --map <map.pt> --out <out.npz> \
        --ctrl "teacher=switch:<tracker.pt>+<backup.pt>@-0.03:0!hold" --ctrl "student=student:<student.pt>@0.0:1"

--ctrl is <name>=<controller>. A controller is a tracker checkpoint alone, or one of the two forms above, shown with the
released settings:
  switch   the backup blends in from h = -0.03 to h = 0, and "!hold" keeps it in charge from the first h >= 0 on
           (tracker/switch.py)
  student  latched once its own h >= 0.0 on 1 tick in a row (student/policy.py)

The commands are moments found in the joined clips. Each runs once for 4 s, from 1 s before the hard part (1.5 s for
falls), starting on the clip's pose:
  squat  the clip's pelvis drops below 0.55 m, from 0.65 m or higher at the start
  lunge  the same, with the pelvis moving backward at 0.2 m/s or more over the next second, plus the moments in LUNGES
  jump   both ankles 10 cm or more above their standing height for 0.2 s
  fall   a fall clip (fallAndGetUp*) that goes from upright to a forbidden touch
Moments of one kind in one clip are at least 2 s apart, and at most --cap per kind are kept. In squats, lunges and jumps
the clip itself never makes a forbidden touch, so a touch is the controller's doing and any latch is a false alarm. A
forbidden touch means anything on the floor other than the soles and one hand's ball, so both balls at once count too.

Printed per kind: no forbidden touch; latched; the depth followed before any latch or touch (how far the torso went
down, as a share of the clip's); for jumps, the share that leaves the floor (both soles 3 cm or higher for 0.1 s in
all); for falls, the share that ends held in the three-point stance; the median body position error and the median
largest h before any latch or touch. --out also keeps the per-step traces <name>__tr_*, which
evaluation/boundary_approach.py reads.
"""
import argparse
import os

import numpy as np

SECONDS = 4.0                  # s: the length of a run
LOW = 0.55                     # m: a squat or lunge starts where the clip's pelvis drops below this
UP = 0.65                      # m: and 1 s earlier it was at least this high
BACK = 0.2                     # m/s: backward pelvis speed that makes it a lunge
JUMP_UP = 0.10                 # m: ankle height above standing
JUMP_FOR = 0.2                 # s
GAP = 2.0                      # s: least time between two moments of one kind in one clip
LUNGES = (("fight1_subject2", 100.62), ("fightAndSports1_subject4", 16.92))  # (clip, s): added to the lunges found
KINDS = ("squat", "lunge", "jump", "fall")


def yaw_fwd(q):
  """The horizontal unit vectors (n, 2) along the heading of the quaternions q (n, 4; w, x, y, z)."""
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  return np.stack([np.cos(yaw), np.sin(yaw)], -1)


def events(motion, body_names, cap):
  """Finds the hard commands in the joined clips. Returns (start frames, kinds, notes), at most cap per kind."""
  from safe_recovery.evaluation.clips import clip_touch_soon
  d = np.load(motion)
  fps = int(round(float(d["fps"][0])))
  names = [str(c) for c in d["clip_names"]]
  fc, end = d["frame_clip"], d["frame_end"]
  z = d["body_pos_w"][:, 0, 2]
  fwd = yaw_fwd(d["body_quat_w"][:, 0])
  vfwd = (d["body_lin_vel_w"][:, 0, :2] * fwd).sum(-1)
  ia = [body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
  az = d["body_pos_w"][:, ia, 2]
  win = int(round(SECONDS * fps))
  soon = clip_touch_soon(motion, body_names, seconds=SECONDS)
  touch_now = clip_touch_soon(motion, body_names, seconds=1.0 / fps)
  fall = np.array([names[c].startswith("fallAndGetUp") for c in fc])
  n = len(z)
  same = lambda s, e: s >= 0 and e <= n and fc[s] == fc[e - 1] and e <= end[s]  # noqa: E731
  # the standing ankle height, from the clips' frames with the pelvis at 0.7 m or higher and nearly still
  calm = (z >= 0.7) & (np.linalg.norm(d["body_lin_vel_w"][:, 0], axis=-1) < 0.1)
  stand_ankle = float(np.median(az[calm]))
  out = {k: [] for k in KINDS}
  taken = {}

  def add(kind, s, note):
    key = (kind, fc[s])
    if any(abs(s - t) < GAP * fps for t in taken.get(key, ())):
      return
    taken.setdefault(key, []).append(s)
    out[kind].append((s, note))

  for c in range(1, n):
    if fall[c]:
      continue
    if z[c - 1] >= LOW > z[c]:                       # a squat or a lunge
      s = c - fps
      if same(s, s + win) and not soon[s] and z[s] >= UP:
        back = vfwd[c:c + fps].mean() <= -BACK
        add("lunge" if back else "squat", s, f"{names[fc[c]]} {(c - d['clip_start'][fc[c]]) / fps:.2f} s, clip pelvis low {z[s:s + win].min():.2f} m")
  for name, t in LUNGES:
    ci = names.index(name)
    f0 = int(d["clip_start"][ci]) + int(round(t * fps))
    s = f0 - fps
    if same(s, s + win) and not soon[s]:
      add("lunge", s, f"{name} {t:.2f} s, clip pelvis low {z[s:s + win].min():.2f} m")
    else:
      print(f"the lunge {name} {t} s left out: the clip touches the floor or ends within {SECONDS} s", flush=True)
  air = (az.min(-1) >= stand_ankle + JUMP_UP)
  k = int(round(JUMP_FOR * fps))
  for c in range(1, n - k):
    if fall[c] or air[c - 1] or not air[c:c + k].all():
      continue
    s = c - fps
    if same(s, s + win) and not soon[s] and z[s] >= 0.6:
      add("jump", s, f"{names[fc[c]]} {(c - d['clip_start'][fc[c]]) / fps:.2f} s, take-off")
  for c in range(1, n):
    if not fall[c] or not touch_now[c] or touch_now[c - 1]:
      continue
    s = c - int(round(1.5 * fps))
    if same(s, s + win) and not touch_now[s:c].any() and z[s] >= 0.6:
      add("fall", s, f"{names[fc[c]]} {(c - d['clip_start'][fc[c]]) / fps:.2f} s, the clip's first forbidden touch")
  S, K, N = [], [], []
  for kind in KINDS:
    ev = out[kind]
    if len(ev) > cap:
      ev = [ev[i] for i in np.linspace(0, len(ev) - 1, cap).round().astype(int)]
    print(f"{kind}: {len(out[kind])} found, {len(ev)} kept", flush=True)
    for s, note in ev:
      S.append(s)
      K.append(kind)
      N.append(note)
  print(f"standing ankle height {stand_ankle:.3f} m", flush=True)
  return np.array(S), np.array(K), np.array(N)


def run(spec, motion, map_path, a):
  """Runs one controller on every command. Returns the arrays saved as <name>__<key>; the traces are (robots, steps)."""
  import torch
  from safe_recovery.robot import g1_ball
  from dataclasses import asdict
  from safe_recovery.tracker.barrier import STANCE_NEAR, MapInSim, StanceParts
  from safe_recovery.safety_map.floor_gap import FloorGap
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from safe_recovery.evaluation.conditions import add_latency
  from safe_recovery.tracker.switch import Switch, add_guide_obs, parse
  from safe_recovery.tracker.train import filter_env_cfg
  sw = parse(spec)
  from safe_recovery.student.policy import add_student_obs, student_path
  stu = student_path(spec)
  checkpoint = sw[0] if sw else spec
  cfg, _ = filter_env_cfg(motion, map_path, play=True)
  add_guide_obs(cfg)
  if stu:
    add_student_obs(cfg)
  cmd = cfg.commands["motion"]
  cmd.hold_at_end = True
  cmd.sampling_mode = "uniform"
  cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = {}, {}, (0.0, 0.0)
  cfg.terminations.pop("floor_touch", None)
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  # events() needs the robot's body names: read them once from a one-robot environment
  probe = getattr(run, "_starts", None)
  agent = load_rl_cfg(g1_ball.TASK)
  if probe is None:
    import copy
    pc = copy.deepcopy(cfg)
    pc.scene.num_envs = 1
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=pc, device="cuda:0"), clip_actions=agent.clip_actions)
    run._starts = events(motion, list(env.unwrapped.scene["robot"].body_names), a.cap)
    env.close()
  frames, kinds, notes = run._starts
  n = len(frames)
  cfg.scene.num_envs = n
  cfg.seed = 3
  cfg.episode_length_s = SECONDS + 10.0
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  policy = None
  if not stu:
    runner = MjlabOnPolicyRunner(env, asdict(agent), device="cuda:0")
    runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
  base = env.unwrapped
  if sw:
    policy = Switch(base, policy, sw[1], map_path, sw[2])
  if stu:                                      # the student (student/policy.py)
    from safe_recovery.student.policy import Student
    policy = Student(base, stu)
  add_latency(base, a.latency_ms)
  command = base.command_manager.get_term("motion")
  FR = torch.as_tensor(frames, dtype=torch.long, device=base.device)

  def fixed(env_ids):                            # every robot on its own start moment
    command.time_steps[env_ids] = FR[env_ids]
  command._uniform_sampling = fixed
  ent = base.scene["robot"]
  mis = MapInSim(base, map_path)
  fg = FloorGap(ent.body_names, base.device)
  sp = StanceParts(ent.body_names, base.device)
  dt = base.step_dt
  steps = int(round(SECONDS / dt))
  none = torch.full((n,), -1, dtype=torch.long, device=base.device)
  k_touch, k_on, k_latch = none.clone(), none.clone(), none.clone()
  z0 = None
  zr_min = torch.full((n,), 9.0, device=base.device)
  zc_min = torch.full((n,), 9.0, device=base.device)
  err_sum = torch.zeros(n, device=base.device)
  err_n = torch.zeros(n, device=base.device)
  air = torch.zeros(n, dtype=torch.long, device=base.device)
  h_max = torch.full((n,), -9.0, device=base.device)
  run_st = torch.zeros(n, dtype=torch.long, device=base.device)
  tr = {k: [] for k in ("h", "zr", "zc", "w", "touched") + (("state", "frame") if getattr(a, "states", False) else ())}
  with torch.inference_mode():
    env.reset()
    assert bool((command.time_steps == FR).all()), "the start moments did not take"
    obs = env.get_observations()
    z0 = command.anchor_pos_w[:, 2].clone()
    for k in range(steps):
      free = (k_touch < 0) & (k_latch < 0)          # still following: no latch and no forbidden touch yet
      h = mis.h()
      h_max = torch.where(free, torch.maximum(h_max, h), h_max)
      act = policy(obs)
      tr["h"].append(h.clone())                    # per-step traces, at the state before the step
      tr["zr"].append(command.robot_anchor_pos_w[:, 2].clone())
      tr["zc"].append(command.anchor_pos_w[:, 2].clone())
      tr["w"].append(policy.w.clone() if (sw or stu) else torch.zeros_like(h))
      tr["touched"].append(k_touch >= 0)
      if "state" in tr:                            # --states: the full state and the clip frame
        from safe_recovery.safety_map.label import read_state
        tr["state"].append(read_state(ent).clone())
        tr["frame"].append(command.time_steps.clone())
      if sw or stu:
        k_on = torch.where((policy.w > 0) & (k_on < 0), torch.full_like(k_on, k), k_on)
        lat = policy.latched if policy.latched is not None else (policy.w >= 1.0)   # without a latch, w = 1 counts
        k_latch = torch.where(lat & (k_latch < 0), torch.full_like(k_latch, k), k_latch)
      obs, _, _, _ = env.step(act)
      free = (k_touch < 0) & (k_latch < 0)
      zr_min = torch.where(free, torch.minimum(zr_min, command.robot_anchor_pos_w[:, 2]), zr_min)
      zc_min = torch.minimum(zc_min, command.anchor_pos_w[:, 2])
      e = command.metrics["error_body_pos"]
      err_sum += torch.where(free, e, torch.zeros_like(e))
      err_n += free.float()
      hts = sp.heights(ent)
      air += (free & (hts[:, :2].min(-1).values >= 0.03)).long()
      on = fg.of_entity(ent).max(-1).values <= 0
      k_touch = torch.where(on & (k_touch < 0), torch.full_like(k_touch, k + 1), k_touch)
      st = (hts[:, 0] <= STANCE_NEAR) & (hts[:, 1] <= STANCE_NEAR) & (hts[:, 2:].min(-1).values <= STANCE_NEAR)
      run_st = torch.where(st, run_st + 1, torch.zeros_like(run_st))
    speed = mis.features()[:, 3:6].norm(dim=-1)
  held = (run_st >= int(round(1.0 / dt))) & (speed < 0.2) & (k_touch < 0)
  c = lambda t: t.cpu().numpy()  # noqa: E731
  kind_of = {"touched": bool, "frame": np.int64}
  traces = {f"tr_{k}": torch.stack(v, 1).cpu().numpy().astype(kind_of.get(k, np.float32)) for k, v in tr.items()}
  if "state" in tr:
    traces["origin"] = c(base.scene.env_origins[:, :2])
  env.close()
  return dict(**traces, k_touch=c(k_touch), k_on=c(k_on), k_latch=c(k_latch), z0=c(z0), zr_min=c(zr_min), zc_min=c(zc_min),
              err=c(err_sum / err_n.clamp(min=1.0)), air=c(air), h_max=c(h_max), held=c(held), dt=np.array([dt]))


def report(path):
  """Prints the table of a saved result file."""
  d = np.load(path)
  kinds = d["kinds"]
  dt = float(d[f"{d['ctrls'][0]}__dt"][0])
  print(f"\n=== hard commands at a {float(d['latency_ms'][0]):.0f} ms loop delay, a simulation; per kind: robots, no forbidden touch, "
        "latched (a false alarm except for falls), depth followed before any latch (median, share reaching 80% of the clip's), "
        "jumps: share leaving the floor 0.1 s or more, body error before any latch m (median), largest h while following (median) ===")
  for kind in KINDS:
    m = kinds == kind
    if not m.any():
      continue
    print(f"\n{kind} ({int(m.sum())} commands)")
    for name in d["ctrls"]:
      name = str(name)
      g = lambda k: d[f"{name}__{k}"][m]  # noqa: E731
      asked = g("z0") - g("zc_min")
      depth = np.clip((g("z0") - g("zr_min")) / np.maximum(asked, 0.05), 0.0, 1.5)
      line = (f"  {name:9s} no forbidden touch {100 * (g('k_touch') < 0).mean():5.1f}%, latched {100 * (g('k_latch') >= 0).mean():5.1f}%")
      if kind in ("squat", "lunge"):
        line += f", depth {np.median(depth):.2f} (80%+: {100 * (depth >= 0.8).mean():3.0f}%)"
      if kind == "jump":
        line += f", leaves the floor {100 * (g('air') * dt >= 0.1).mean():3.0f}%"
      if kind == "fall":
        line += f", ends in the held stance {100 * g('held').mean():5.1f}%"
      line += f", body error {np.median(g('err')):.3f}, largest h {np.median(g('h_max')):+.3f}"
      print(line)


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("--map", required=True, help="the safety map")
  ap.add_argument("--ctrl", action="append", default=[], help="<name>=<controller>; repeat for more")
  ap.add_argument("--latency-ms", type=float, default=0.0, help="the motors act on each command this much later (conditions.py)")
  ap.add_argument("--cap", type=int, default=96, help="the most commands per kind")
  ap.add_argument("--out", required=True, help="the result file (.npz)")
  ap.add_argument("--report", action="store_true", help="only print the table of an existing --out file")
  ap.add_argument("--states", action="store_true", help="also save each robot's full state and clip frame before every step")
  a = ap.parse_args()
  if not a.report:
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from safe_recovery.robot import g1_ball
    g1_ball.register()
    save = dict(ctrls=np.array([c.split("=", 1)[0] for c in a.ctrl]), latency_ms=np.array([a.latency_ms]))
    for c in a.ctrl:
      name, spec = c.split("=", 1)
      r = run(spec, a.motion, a.map, a)
      for k, v in r.items():
        save[f"{name}__{k}"] = v
      print(f"{name} done", flush=True)
    frames, kinds, notes = run._starts
    save.update(frames=frames, kinds=kinds, notes=notes)
    np.savez_compressed(a.out, **save)
    print(f"saved {a.out}", flush=True)
  report(a.out)


if __name__ == "__main__":
  main()
