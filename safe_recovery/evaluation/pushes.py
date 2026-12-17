"""The mid-stride push test: robots walking on recorded clips get one push on the torso while one foot is in the air.

    python -m safe_recovery.evaluation.pushes <joined.npz> --map <map.pt> --out <result.npz> \
        --name teacher --name student "switch:<tracker.pt>+<backup.pt>@-0.03:0!hold" "student:<student.pt>@0.0:1"

A controller is a tracker checkpoint alone, or one of the two forms above, shown with the released settings:
  switch   the backup blends in from h = -0.03 to h = 0, and "!hold" keeps it in charge from the first h >= 0 on
           (tracker/switch.py)
  student  latched once its own h >= 0.0 on 1 tick in a row (student/policy.py)

Starts. --starts moments of each kind, spread over the walk clips, with the pelvis at 0.7 m or higher throughout:
  straight  0.7 m/s or faster and turning under 8 degrees a second, on average from 1 to 2 s after the start
  turning   0.4 m/s or faster and turning 35 degrees a second or more
Each start runs once per direction (forward, backward, left, right of the pelvis's heading) and force, plus once without
a push. The robot starts on the clip's pose and follows the clip.

Push. After 1 s, at the first step with one sole within 1 cm of the floor and the other 3 cm or higher (at 3 s if none
comes), a horizontal force acts on the torso link for --for s. There is no other disturbance. The student still reads
its own noisy sensors. --latency-ms and --mu add a loop delay and change the floor grip (evaluation/conditions.py).

Printed: the share of robots with no forbidden touch per direction and force, how many end held in the three-point
stance (the last 1 s, centre of mass under 0.2 m/s), the time from the push to the first w > 0 and to the latch, how far
planted points slid, and the largest push each start survives. A forbidden touch means anything on the floor other than
the soles and one hand's ball, so both balls at once count too.

--out gets one row per robot: frames, kinds, dirs (index into DIRS), forces, and <name>__<key> for every controller,
with times as step numbers (-1: never). --hands adds the arrays evaluation/hand_loads.py summarizes.
"""
import argparse
import os

DIRS = ("forward", "backward", "left", "right")


def find_starts(motion, k, seconds, seed=0, avoid=None, spacing=None):
  """Draws k starts of each kind (k: a number, or a dict per kind) from the walk clips. Returns the start frames per
  kind, {frame: (clip name, time in the clip)}, and how many candidates each kind had. avoid(frame) is True for moments
  to leave out; spacing is the least time between two chosen starts in s (default: twice the run)."""
  import numpy as np
  d = np.load(motion)
  fps = float(d["fps"][0])
  names = [str(c) for c in d["clip_names"]]
  clip, end = d["frame_clip"], d["frame_end"]
  v = np.linalg.norm(d["body_lin_vel_w"][:, 0, :2], axis=-1)
  yr = d["body_ang_vel_w"][:, 0, 2]
  z = d["body_pos_w"][:, 0, 2]
  span, a, b = int(round(seconds * fps)), int(round(1.0 * fps)), int(round(2.0 * fps))
  gap = 2 * span if spacing is None else int(round(spacing * fps))
  out = {"straight": [], "turning": []}
  for f in range(0, len(clip) - span, int(round(0.5 * fps))):
    if not names[clip[f]].startswith("walk") or f + span + int(0.5 * fps) >= end[f] or z[f:f + span].min() < 0.7:
      continue
    if avoid is not None and avoid(f):
      continue
    sp, turn = v[f + a:f + b].mean(), abs(yr[f + a:f + b].mean())
    if sp >= 0.7 and turn < np.radians(8.0):
      out["straight"].append(f)
    elif sp >= 0.4 and turn >= np.radians(35.0):
      out["turning"].append(f)
  rng = np.random.default_rng(seed)
  pick = {}
  for kind, fs in out.items():
    kk = k[kind] if isinstance(k, dict) else k
    fs = np.array(fs)
    assert len(fs) >= kk, f"only {len(fs)} {kind} starts"
    by = {}
    for f in fs:
      by.setdefault(int(clip[f]), []).append(int(f))
    chosen, order = [], list(by)
    rng.shuffle(order)
    while len(chosen) < kk:                       # one per clip in turn, to spread the starts over the clips
      had = len(chosen)
      for c in order:
        rest = [f for f in by[c] if all(abs(f - g) > gap for g in chosen)]
        if rest and len(chosen) < kk:
          chosen.append(int(rng.choice(rest)))
      assert len(chosen) > had, f"only {len(chosen)} {kind} starts {gap / fps:.0f} s apart"
    pick[kind] = sorted(chosen)
  info = {f: (names[clip[f]], (f - int(d["clip_start"][clip[f]])) / fps) for fs in pick.values() for f in fs}
  return pick, info, len(out["straight"]), len(out["turning"])


def run(spec, motion, map_path, frames, forces, dirs, a):
  """Runs one controller, one robot per row of (frames, forces, dirs). Returns the arrays saved as <name>__<key>."""
  import numpy as np
  import torch
  from safe_recovery.robot import g1_ball
  from dataclasses import asdict
  from safe_recovery.tracker.barrier import STANCE_NEAR, MapInSim, StanceParts
  from safe_recovery.safety_map.floor_gap import FloorGap
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from safe_recovery.evaluation.lunge_push import push
  from safe_recovery.evaluation.conditions import Slide, add_latency, set_grip
  from safe_recovery.tracker.switch import Switch, add_guide_obs, parse
  from safe_recovery.tracker.train import filter_env_cfg
  from safe_recovery.evaluation import hand_loads
  sw = parse(spec)
  from safe_recovery.student.policy import add_student_obs, student_path
  stu = student_path(spec)
  checkpoint = sw[0] if sw else spec
  n = len(frames)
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
  cfg.scene.num_envs = n
  cfg.seed = 3
  cfg.episode_length_s = a.seconds + 10.0
  if a.hands:
    hand_loads.add_hand_sensor(cfg)
  agent = load_rl_cfg(g1_ball.TASK)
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
  if a.mu is not None:
    set_grip(base, a.mu)
  hand = None
  if a.hands:
    hand = hand_loads.HandRecorder(base)
    hand_loads.hook(base, hand)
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
  slide = Slide(sp, n, base.device, dt)
  F = torch.as_tensor(forces, dtype=torch.float32, device=base.device)
  D = torch.as_tensor(dirs, dtype=torch.long, device=base.device)
  dur, warm, late = int(round(a.dur / dt)), int(round(1.0 / dt)), int(round(3.0 / dt))
  none = torch.full((n,), -1, dtype=torch.long, device=base.device)
  k_push, k_touch, k_on, k_latch, k_pre = none.clone(), none.clone(), none.clone(), none.clone(), none.clone()
  single_found = torch.zeros(n, dtype=torch.bool, device=base.device)
  vec = torch.zeros(n, 3, device=base.device)
  run_st = torch.zeros(n, dtype=torch.long, device=base.device)
  stance_ever = torch.zeros(n, dtype=torch.bool, device=base.device)
  with torch.inference_mode():
    env.reset()
    assert bool((command.time_steps == FR).all()), "the start moments did not take"
    obs = env.get_observations()
    if hand is not None:
      hand.reset()
      hand.on = True
    for k in range(int(round(a.seconds / dt))):
      if k >= warm:
        hts = sp.heights(ent)[:, :2]
        single = (hts.min(-1).values <= STANCE_NEAR) & (hts.max(-1).values >= 0.03)
        go = (k_push < 0) & (single | (k >= late))
        if bool(go.any()):
          q = ent.data.root_link_pose_w[:, 3:7]
          w_, x_, y_, z_ = q.unbind(-1)
          yaw = torch.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
          fwd = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
          left = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)
          d = torch.stack([fwd, -fwd, left, -left], 1)[torch.arange(n, device=base.device), D]
          vec = torch.where(go[:, None], d, vec)
          single_found |= go & single
          k_push = torch.where(go, torch.full_like(k_push, k), k_push)
      acting = (k_push >= 0) & (k - k_push < dur)
      push(base, torch.where(acting[:, None], F[:, None] * vec, torch.zeros_like(vec)))
      if hand is not None:
        hand.alive[:] = k_touch < 0                # hand loads count until the first forbidden touch
      act = policy(obs)
      if sw or stu:
        lat = policy.latched if policy.latched is not None else (policy.w >= 1)
        k_on = torch.where((policy.w > 0) & (k_on < 0) & (k_push >= 0), torch.full_like(k_on, k), k_on)
        k_latch = torch.where(lat & (k_latch < 0), torch.full_like(k_latch, k), k_latch)
        k_pre = torch.where(lat & (k_pre < 0) & (k_push < 0), torch.full_like(k_pre, k), k_pre)
      obs, _, _, _ = env.step(act)
      if hand is not None:
        hand.step()
      on = fg(ent.data.body_link_pose_w[..., :3], ent.data.body_link_pose_w[..., 3:7]).max(-1).values <= 0
      k_touch = torch.where(on & (k_touch < 0), torch.full_like(k_touch, k + 1), k_touch)
      pts = sp.heights(ent)
      st = (pts[:, 0] <= STANCE_NEAR) & (pts[:, 1] <= STANCE_NEAR) & (pts[:, 2:].min(-1).values <= STANCE_NEAR)
      run_st = torch.where(st, run_st + 1, torch.zeros_like(run_st))
      stance_ever |= st
      slide.update(ent)
      mis.h()
    speed = mis._f[:, 3:6].norm(dim=-1)
  held = (run_st >= int(round(1.0 / dt))) & (speed < 0.2) & (k_touch < 0)
  extra = hand.result() if hand is not None else {}
  env.close()
  c = lambda t: t.cpu().numpy()  # noqa: E731
  return dict(**extra, k_push=c(k_push), k_touch=c(k_touch), k_on=c(k_on), k_latch=c(k_latch), k_pre=c(k_pre), held=c(held), single=c(single_found),
              slide=c(slide.result()), slide_parts=c(slide.worst), stance_ever=c(stance_ever),
              stance_heights=torch.cat(slide.heights).numpy() if slide.heights else np.zeros(0),
              switch=bool(sw or stu), dt=dt)


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("controllers", nargs="+", help="a tracker checkpoint, a switch:... spec or a student:... spec")
  ap.add_argument("--map", required=True, help="the safety map")
  ap.add_argument("--out", required=True, help="the result file (.npz)")
  ap.add_argument("--starts", type=int, default=12, help="starts of each kind")
  ap.add_argument("--forces", default="150,200,250,300,350", help="push forces, N")
  ap.add_argument("--for", dest="dur", type=float, default=0.2, help="how long the push lasts, s")
  ap.add_argument("--seconds", type=float, default=5.0, help="length of a run")
  ap.add_argument("--name", action="append", default=[], help="a short name per controller, in order")
  ap.add_argument("--latency-ms", type=float, default=0.0, help="the motors act on each command this much later (conditions.py)")
  ap.add_argument("--mu", type=float, default=None, help="friction of the soles and hand balls (nominal 0.6)")
  ap.add_argument("--seed", type=int, default=0, help="seed of the start draw")
  ap.add_argument("--avoid-test", type=int, default=0, help="leave out moments whose run would overlap the seed-0 test with "
                  "this many starts per kind, for a fresh set of starts")
  ap.add_argument("--avoid-frames", action="append", default=[], help="<npz>:<key>:<seconds>: leave out moments within "
                  "that many seconds of these frames, such as a training set's (backup/handover_starts.py: <out.npz>:frame:1)")
  ap.add_argument("--hands", action="store_true", help="also record hand touchdowns, floor forces and arm torques (hand_loads.py)")
  ap.add_argument("--spacing", type=float, default=None, help="least time between two starts, s (default twice --seconds)")
  ap.add_argument("--kinds", default="", help="counts per kind, for example straight=12,turning=24 (default: --starts each)")
  a = ap.parse_args()

  import numpy as np
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  fps = float(np.load(a.motion)["fps"][0])
  away = []                                      # (frames, half window in frames)
  if a.avoid_test:
    old, _, _, _ = find_starts(a.motion, a.avoid_test, a.seconds)
    away.append((np.array(old["straight"] + old["turning"]), int(round((a.seconds + 1.0) * fps))))
  for spec in a.avoid_frames:
    path, key, sec = spec.rsplit(":", 2)
    away.append((np.unique(np.load(path)[key]), int(round(float(sec) * fps))))
  avoid = (lambda f: any(bool((np.abs(fr - f) < w).any()) for fr, w in away)) if away else None  # noqa: E731
  want = {kv.split('=')[0]: int(kv.split('=')[1]) for kv in a.kinds.split(',')} if a.kinds else a.starts
  pick, info, ns, nt = find_starts(a.motion, want, a.seconds, seed=a.seed, avoid=avoid, spacing=a.spacing)
  if away:
    print(f"fresh starts: seed {a.seed}, left out the moments near {', '.join(f'{len(fr)} frames (+-{w / fps:.1f} s)' for fr, w in away)}", flush=True)
  sizes = [float(v) for v in a.forces.split(",")]
  rows = []                                      # (start frame, kind, direction index, force)
  for kind, fs in pick.items():
    for f in fs:
      rows.append((f, kind, 0, 0.0))             # the control, no push
      for di in range(4):
        for s in sizes:
          rows.append((f, kind, di, s))
  frames = np.array([r[0] for r in rows])
  kinds = np.array([r[1] for r in rows])
  dirs = np.array([r[2] for r in rows])
  forces = np.array([r[3] for r in rows])
  print(f"mid-stride push sweep: {ns} straight and {nt} turning candidate starts in the walk clips, {want} of each; "
        f"{len(rows)} robots per controller; pushes {sizes} N for {a.dur} s; loop delay {a.latency_ms:.0f} ms; grip "
        f"{'nominal (0.6)' if a.mu is None else a.mu}; a simulation", flush=True)
  for f in pick["straight"] + pick["turning"]:
    print(f"  start {f}: {info[f][0]} at {info[f][1]:.1f} s ({'straight' if f in pick['straight'] else 'turning'})", flush=True)
  names = a.name + [os.path.basename(c)[:20] for c in a.controllers[len(a.name):]]
  res = {}
  for spec, name in zip(a.controllers, names):
    res[name] = run(spec, a.motion, a.map, frames, forces, dirs, a)
    print(f"{name}: done", flush=True)
  dt = next(iter(res.values()))["dt"]
  np.savez(a.out, frames=frames, kinds=kinds, dirs=dirs, forces=forces, names=np.array(names),
           clip=np.array([info[f][0] for f in frames]), clip_s=np.array([info[f][1] for f in frames]), dt=np.array([dt]),
           **{f"{name}__{k}": v for name, r in res.items() for k, v in r.items() if k not in ("switch", "dt")})
  push_mask = forces > 0
  for name, r in res.items():
    ctrl = ~push_mask
    line = f"{name}, no push: a forbidden touch on {100 * (r['k_touch'][ctrl] >= 0).mean():.0f}% of {int(ctrl.sum())} starts"
    if r["switch"]:
      line += f", latched on {100 * (r['k_latch'][ctrl] >= 0).mean():.0f}%; pushed robots latched before their push: {100 * (r['k_pre'][push_mask] >= 0).mean():.0f}%"
    line += f"; pushed robots pushed in single support: {100 * r['single'][push_mask].mean():.0f}%; touched before their push: {100 * ((r['k_touch'] >= 0) & (r['k_touch'] <= r['k_push']))[push_mask].mean():.0f}%"
    print(line, flush=True)
  print("\ncatch envelope: the share of robots with no forbidden touch; for a switch or a student, the share held in the stance "
        "at the end, and the median time from the push's start to the first w above 0 and to the latch (robots that got there)")
  for kind in ("all", "straight", "turning"):
    km = np.ones(len(rows), bool) if kind == "all" else kinds == kind
    print(f"\n{kind} walking starts" if kind != "all" else "\nall starts")
    head = f"{'direction':10s} {'push N':>6s} {'robots':>6s}"
    for name, r in res.items():
      head += f" | {name:>22s} {'no touch':>8s}" + (f" {'held':>5s} {'w on s':>6s} {'latch s':>7s}" if r["switch"] else "")
    print(head)
    for di, dn in enumerate(DIRS):
      for s in sizes:
        m = km & push_mask & (dirs == di) & (forces == s)
        row = f"{dn:10s} {s:6.0f} {int(m.sum()):6d}"
        for name, r in res.items():
          ok = r["k_touch"][m] < 0
          row += f" | {'':>22s} {100 * ok.mean():7.0f}%"
          if r["switch"]:
            lat = r["k_latch"][m] >= 0
            on = r["k_on"][m] >= 0
            ron = (r["k_on"][m][on] - r["k_push"][m][on]) * dt
            rl = (r["k_latch"][m][lat] - r["k_push"][m][lat]) * dt
            row += f" {100 * r['held'][m].mean():4.0f}% {np.median(ron) if len(ron) else float('nan'):6.2f} {np.median(rl) if len(rl) else float('nan'):7.2f}"
        print(row)
  print("\nplanted points slipping: of the pushed robots that were in the three-point stance at some step, the share, the median and the "
        "largest slip of a planted sole or ball from where it touched down (cm), and the share that slipped over 5 cm")
  for name, r in res.items():
    m = push_mask & r["stance_ever"]
    sl = 100 * r["slide"][m]
    print(f"{name}: in the stance {100 * m.sum() / push_mask.sum():.0f}% of pushed robots; slide median {np.median(sl) if len(sl) else float('nan'):.1f} cm, "
          f"largest {sl.max() if len(sl) else float('nan'):.1f} cm, over 5 cm {100 * (sl > 5).mean() if len(sl) else float('nan'):.0f}%", flush=True)
    sh = 1000 * r["stance_heights"]
    if len(sh):
      print(f"  the stance parts' heights while in the stance (every 10th step): " +
            ", ".join(f"{q}% {np.percentile(sh, q):.1f} mm" for q in (10, 50, 75, 90, 99)), flush=True)
  print("\nthe largest push each start survives, with every smaller push survived too (0: not even the smallest), median over starts, "
        "and the share of starts that survive every size")
  for kind in ("all", "straight", "turning"):
    km = np.ones(len(rows), bool) if kind == "all" else kinds == kind
    line = f"{kind:9s}"
    for name, r in res.items():
      parts = []
      for di, dn in enumerate(DIRS):
        best = []
        for f in np.unique(frames[km]):
          ok = [bool(r["k_touch"][(frames == f) & (dirs == di) & (forces == s)][0] < 0) for s in sizes]
          b = 0.0
          for s, o in zip(sizes, ok):
            if not o:
              break
            b = s
          best.append(b)
        best = np.array(best)
        parts.append(f"{dn} {np.median(best):.0f} N ({100 * (best == sizes[-1]).mean():.0f}% all)")
      line += f" | {name}: " + ", ".join(parts)
    print(line)


if __name__ == "__main__":
  main()
