"""The clip test: runs controllers on the same recorded clips from the same starting moments and compares how they do.

    python -m safe_recovery.evaluation.clips <joined.npz> --map <map.pt> --before <controller> --after <controller> ...

Each robot starts at a random moment of the joined clips and follows its clip for --seconds. Nothing stops it when it
leaves the clip, nothing pushes it, and a clip that ends holds its last frame as the command.

A controller is one of:
    <model.pt>                                     a tracker alone, or a backup policy alone (told apart by the
                                                   filter.json in its folder)
    switch:<tracker.pt>+<backup.pt>@-0.03:0!hold   the teacher. The backup blends in from h = -0.03 to h = 0, and
                                                   "!hold" keeps it in charge from the first h >= 0 on. Without "!hold"
                                                   the weight follows h up and down. Full form: tracker/switch.py
    student:<student.pt>@0.0:1                     the student, latched once its own h >= 0.0 on 1 tick in a row
The numbers shown are the released settings. The --before row is called "before", the others after their checkpoint's
folder.

Printed, for the fall clips (fallAndGetUp*) and the others, split by how each robot starts:
  1. shares of time: the map reads unsafe (h > 0); the torso is below 0.4 m, and the clip's own torso is; a forbidden
     part is on the floor (all but the soles and the right hand's ball), also while the map reads safe; a part other
     than either hand's ball is on the floor; and the mean body position error against the clip
  2. how each run ends: no forbidden touch, reaches or holds the three-point stance, stands still, ends upright
  3. for a switch or a student: how often the blend weight w is above 0 and how long before the first forbidden touch
  4. for a held latch: how often it closes, before or after a forbidden touch, and whether the stance is kept to the
     end. For "!latch": whether the robot is let go, stands up and tracks again
From table 2 on, a forbidden touch means anything on the floor other than the soles and one hand's ball, so both balls at
once count too.
"""
import argparse
import os

_SOON = None                                  # clip_touch_soon of the motion, computed once


def run(checkpoint, motion, map_path, robots, seconds, seed, latency_ms=0.0, mu=None, dr=False):
  """Runs one controller. Returns arrays of shape (steps, robots), plus each robot's start frame."""
  from dataclasses import asdict

  import numpy as np
  import torch
  from safe_recovery.robot import g1_ball
  from safe_recovery.tracker.barrier import STANCE_NEAR, MapInSim, StanceParts
  from safe_recovery.safety_map.floor_gap import FloorGap
  from safe_recovery.backup.stance_env import is_stance, stance_obs
  from safe_recovery.tracker.train import filter_env_cfg
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg

  from safe_recovery.tracker.switch import Switch, add_guide_obs, parse
  sw = parse(checkpoint)                       # tracker and backup policy with a run-time switch (tracker/switch.py)
  from safe_recovery.student.policy import add_student_obs, student_path
  stu = student_path(checkpoint)
  if sw:
    checkpoint = sw[0]
  cfg, _ = filter_env_cfg(motion, map_path)
  if sw or stu:
    add_guide_obs(cfg)
    if stu:
      add_student_obs(cfg)
  elif is_stance(checkpoint):
    stance_obs(cfg)
  cfg.commands["motion"].hold_at_end = True
  cfg.scene.num_envs = robots
  cfg.seed = seed
  cfg.episode_length_s = seconds + 5.0
  cmd = cfg.commands["motion"]
  cmd.sampling_mode = "uniform"
  for name in ("base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  if dr:                                       # randomize each robot (student/harvest.py)
    from safe_recovery.student.harvest import add_dr
    add_dr(cfg)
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
  from safe_recovery.evaluation.conditions import add_latency, set_grip
  if dr:                                       # a delay of 0 to 30 ms per robot; add_dr draws the grip
    from safe_recovery.backup.env import MAX_LAG, add_random_latency
    add_random_latency(base, MAX_LAG)
  else:
    add_latency(base, latency_ms)
  if mu is not None and not dr:
    set_grip(base, mu)
  mis = MapInSim(base, map_path)
  fg = FloorGap(base.scene["robot"].body_names, base.device)
  sp = StanceParts(base.scene["robot"].body_names, base.device)
  command = base.command_manager.get_term("motion")
  names = [str(c) for c in np.load(motion)["clip_names"]]
  falls = torch.tensor([n.startswith("fallAndGetUp") for n in names], device=base.device)
  obs = env.get_observations()
  start = command.time_steps.clone().cpu().numpy()
  global _SOON
  if _SOON is None:
    _SOON = clip_touch_soon(motion, base.scene["robot"].body_names)
  out = {k: [] for k in ("h", "z", "zref", "err", "fall", "gap", "stance", "speed")}
  for _ in range(int(round(seconds / base.step_dt))):
    with torch.inference_mode():
      obs, _, _, _ = env.step(policy(obs))
      out["h"].append(mis.h().clone())
      out["z"].append(command.robot_anchor_pos_w[:, 2].clone())
      out["zref"].append(command.anchor_pos_w[:, 2].clone())
      out["err"].append(command.metrics["error_body_pos"].clone())
      out["fall"].append(falls[command.clip_index].clone())
      out["gap"].append(fg.of_entity(base.scene["robot"]).clone())          # (robots, 2)
      hs = sp.heights(base.scene["robot"])
      out["stance"].append((hs[:, 0] <= STANCE_NEAR) & (hs[:, 1] <= STANCE_NEAR) & (hs[:, 2:].min(-1).values <= STANCE_NEAR))
      out["speed"].append(mis._f[:, 3:6].norm(dim=-1).clone())
      if sw or stu:
        out.setdefault("w", []).append(policy.w)                            # the blend weight of this step's action
        # a switch without a latch has no latched state: w = 1 (the backup alone at that step) counts in its place, as in
        # pushes.py; w may fall back below 1 later
        lt = policy.latched if policy.latched is not None else (policy.w >= 1.0)
        out.setdefault("latched", []).append(lt.clone())
  env.close()
  r = {k: torch.stack(v).cpu().numpy() for k, v in out.items()}
  r["start"] = start
  r["soon"] = _SOON[start]
  r["hold"] = (bool(sw) and sw[2][2] == "hold") or bool(stu)
  r["unlatched"] = bool(sw) and not sw[2][2]     # the hold table counts w = 1 at some step as latched
  return r


def clip_touch_soon(motion, body_names, seconds=2.0):
  """Per frame of the joined clips: does the clip's own pose make a forbidden touch (anything on the floor but the
  soles and one hand's ball) within the next `seconds` of the same clip, this frame included?"""
  import numpy as np
  import torch
  from safe_recovery.safety_map.floor_gap import FloorGap
  d = np.load(motion)
  fps = float(d["fps"][0])
  pos, quat = torch.as_tensor(d["body_pos_w"]), torch.as_tensor(d["body_quat_w"])
  assert pos.shape[1] == len(body_names), f"the motion has {pos.shape[1]} bodies, the robot {len(body_names)}"
  fg = FloorGap(list(body_names))
  gap = torch.cat([fg(pos[i:i + 20000], quat[i:i + 20000]) for i in range(0, len(pos), 20000)])
  touch = (gap.max(-1).values <= 0).numpy()
  end = d["frame_end"]
  n, k = len(touch), int(round(seconds * fps))
  csum = np.concatenate([[0], np.cumsum(touch)])
  idx = np.arange(n)
  stop = np.minimum(idx + k, end)                     # frames idx .. stop-1, within the clip
  return (csum[stop] - csum[idx]) > 0


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("--map", required=True, help="the safety map")
  ap.add_argument("--before", required=True, help="the baseline controller")
  ap.add_argument("--after", required=True, nargs="+", help="the controllers to compare with it")
  ap.add_argument("--robots", type=int, default=1024)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--seed", type=int, default=7)
  ap.add_argument("--latency-ms", type=float, default=0.0, help="the motors act on each command this much later (conditions.py)")
  ap.add_argument("--mu", type=float, default=None, help="friction of the soles and hand balls (conditions.py; nominal 0.6)")
  ap.add_argument("--dr", action="store_true", help="randomize each robot (student/harvest.py: delay 0 to 30 ms, grip, mass, "
                  "CoM, strength, gains) in place of --latency-ms and --mu")
  a = ap.parse_args()
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  print(f"{'controller':10s} {'clips, start':16s} {'map unsafe':>10s} {'torso < 0.4 m':>15s} {'clip asks < 0.4 m':>18s} {'low, map safe':>14s} {'part on floor':>14s} {'floor, map safe':>16s} {'not a hand ball':>16s} {'body error, m':>14s}")
  from safe_recovery.tracker.switch import label
  runs = [("before", a.before)] + [(label(ck), ck) for ck in a.after]
  import numpy as np
  ends, switch_lines, loop_lines, hold_lines = [], [], [], []
  unlatched_seen = False
  first = None
  for name, ck in runs:
    r = run(ck, os.path.abspath(a.motion), os.path.abspath(a.map), a.robots, a.seconds, a.seed, a.latency_ms, a.mu, a.dr)
    body_all = r["gap"].max(-1) <= 0                                         # (steps, robots)
    start_floor = np.broadcast_to(body_all[0], body_all.shape)               # per robot: does it start on the floor
    for group, gsel in (("falls", r["fall"]), ("other", ~r["fall"])):
      for start, ssel in (("", None), ("upright", ~start_floor), ("on floor", start_floor)):
        sel = gsel if ssel is None else gsel & ssel
        if not sel.any():
          continue
        low = r['z'][sel] < 0.4
        g = r['gap'][sel]
        on = g[:, 0] <= 0                       # something other than the soles and the right hand's ball is down
        body = g.max(-1) <= 0                   # something other than the soles and one ball is down
        label = f"{group} {start}".strip()
        print(f"{name:10s} {label:16s} {100 * (r['h'][sel] > 0).mean():9.1f}% {100 * low.mean():14.1f}% "
              f"{100 * (r['zref'][sel] < 0.4).mean():17.1f}% {100 * (low & (r['h'][sel] <= 0)).mean():13.1f}% {100 * on.mean():13.1f}% "
              f"{100 * (on & (r['h'][sel] <= 0)).mean():15.1f}% {100 * body.mean():15.1f}% {r['err'][sel].mean():14.3f}", flush=True)
    if first is None:
      first = r["start"]
    same = "same starts as the first controller" if (r["start"] == first).all() else "STARTS DIFFER from the first controller"
    print(f"{name:10s} {same}", flush=True)
    clean = ~body_all.any(0)                                                  # per robot: no forbidden touch in the run
    st = r["stance"]
    never = 10 ** 6
    first_touch = np.where(body_all.any(0), body_all.argmax(0), never)
    first_stance = np.where(st.any(0), st.argmax(0), never)
    reached = first_stance < first_touch                                      # in the stance before any forbidden touch
    held = clean & st[-50:].all(0) & (r["speed"][-1] < 0.2)                   # the whole last second, still at the end
    upright_end = r["z"][-1] >= 0.6
    still = clean & ~st[-1] & upright_end & (r["speed"][-1] < 0.2)
    up = ~body_all[0]
    for group, start, s in (("other", "upright", ~r["fall"][0] & up), ("falls", "upright", r["fall"][0] & up),
                            ("falls", "pre-fall", r["fall"][0] & up & r["soon"]), ("all", "on floor", body_all[0])):
      if s.any():
        t = first_stance[s & reached] * 0.02
        ends.append(f"{name:10s} {group:6s} {start:9s} {int(s.sum()):7d} {100 * clean[s].mean():19.1f}% {100 * reached[s].mean():15.1f}% "
                    f"{100 * held[s].mean():17.1f}% {100 * still[s].mean():20.1f}% {100 * upright_end[s].mean():13.1f}% "
                    f"{(f'{np.median(t):.2f}' if len(t) else '-'):>17s}")
        if "w" in r:                            # a switch or a student: how much, how early and how often it hands over
          w = r["w"]
          on, mid = w > 0, (w > 0) & (w < 1)
          first_on = np.where(on.any(0), on.argmax(0), never)
          touched = s & (first_touch < never)
          early = touched & (first_on < first_touch)
          lead = (first_touch[early] - first_on[early]) * 0.02
          ups = ((on[1:] & ~on[:-1]).sum(0))[s]
          switch_lines.append(f"{name:10s} {group:6s} {start:9s} {int(s.sum()):7d} {100 * on[:, s].mean():9.1f}% {100 * mid[:, s].mean():11.1f}% "
                              f"{ups.mean():9.2f} {int(touched.sum()):8d} {(100 * early.sum() / max(1, touched.sum())):12.1f}% "
                              f"{(f'{np.median(lead):.2f}' if len(lead) else '-'):>12s}")
          if r["hold"] or r["unlatched"]:      # a held latch: caught, and kept in the stance to the end?
            unlatched_seen = unlatched_seen or r["unlatched"]
            L = r["latched"]
            ever = L.any(0)
            t_latch = np.where(ever, L.argmax(0), never)
            before = ever & (first_touch < t_latch)
            after = np.array([ever[i] and body_all[t_latch[i]:, i].any() for i in range(L.shape[1])])
            kept = ever & clean & st[-50:].all(0) & (r["speed"][-1] < 0.2)
            tl = t_latch[s & ever] * 0.02
            late = ever & (t_latch >= 50)       # latched after the first second: not a start already over the line
            hold_lines.append(f"{name:10s} {group:6s} {start:9s} {int(s.sum()):7d} {100 * ever[s].mean():9.1f}% {100 * late[s].mean():12.1f}% "
                              f"{100 * (ever & ~before)[s].mean():19.1f}% "
                              f"{100 * kept[s].mean():20.1f}% {100 * before[s].mean():14.1f}% {100 * after[s].mean():13.1f}% "
                              f"{(f'{np.median(tl):.2f}' if len(tl) else '-'):>14s}")
          elif "latched" in r and r["latched"].any():  # "!latch"
            L = r["latched"]
            caught = (L & st).any(0)                                             # held by the latch in the stance at some step
            rel_t = np.where((~L[1:] & L[:-1]).any(0), (~L[1:] & L[:-1]).argmax(0) + 1, never)   # the first let-go
            released = rel_t < never
            stood, tracked = np.zeros_like(released), np.zeros_like(released)
            for i in np.flatnonzero(s & released):
              t0 = rel_t[i]
              win = slice(t0, min(t0 + 150, body_all.shape[0]))                 # 3 s after the let-go
              touch_after = np.flatnonzero(body_all[t0:, i])
              t_touch = t0 + touch_after[0] if len(touch_after) else never
              up_at = np.flatnonzero(r["z"][win, i] >= 0.6)
              if len(up_at) and t0 + up_at[0] < t_touch:
                stood[i] = True
                good = (r["err"][t0 + up_at[0]:, i] < 0.2).astype(int)           # tracking again: body error under 0.2 m
                runs = np.convolve(good, np.ones(50, int), "valid") if len(good) >= 50 else np.zeros(1)
                ok = np.flatnonzero(runs >= 50)
                tracked[i] = len(ok) > 0 and (t0 + up_at[0] + ok[0] + 50 <= t_touch)
            loop_lines.append(f"{name:10s} {group:6s} {start:9s} {int(s.sum()):7d} {100 * caught[s].mean():10.1f}% {100 * released[s].mean():9.1f}% "
                              f"{100 * stood[s].mean():10.1f}% {100 * tracked[s].mean():12.1f}% "
                              f"{(100 * stood[s & released].mean() if (s & released).any() else float('nan')):17.1f}%")
  print(f"\nper robot, how the run ends (grouped by the clip and the pose it starts on; pre-fall: an upright start whose clip puts "
        f"a forbidden part on the floor within 2 s; reaches: in the stance before any forbidden touch; holds: in the stance the "
        f"whole last second, centre of mass under 0.2 m/s at the end, no forbidden touch in the run):")
  print(f"{'controller':10s} {'clips':6s} {'start':9s} {'robots':>7s} {'no forbidden touch':>20s} {'reaches stance':>16s} "
        f"{'holds stance 1 s':>18s} {'ends standing still':>21s} {'ends upright':>14s} {'median s to stance':>18s}")
  print("\n".join(ends), flush=True)
  if switch_lines:
    print(f"\nthe switch (tracker/switch.py), per robot group: the share of steps with w > 0 and with 0 < w < 1 (mid-blend), how "
          f"often w turns on per robot, and of the robots with a forbidden touch, how many had w > 0 before it and the median "
          f"lead from the first w > 0 to the touch:")
    print(f"{'controller':10s} {'clips':6s} {'start':9s} {'robots':>7s} {'w > 0':>10s} {'mid-blend':>12s} {'turns on':>9s} "
          f"{'touched':>8s} {'w on before':>13s} {'lead, s':>12s}")
    print("\n".join(switch_lines), flush=True)
  if loop_lines:
    print(f"\nthe loop with the latch, per robot group: caught (held by the latch in the three-point stance at some step), let go "
          f"(the latch released), up again (the torso at 0.6 m or higher within 3 s of the let-go, before any forbidden touch), "
          f"tracking again (then 1 s with the body error under 0.2 m, before any forbidden touch); the last column of those let go:")
    print(f"{'controller':10s} {'clips':6s} {'start':9s} {'robots':>7s} {'caught':>11s} {'let go':>10s} {'up again':>11s} "
          f"{'tracking again':>13s} {'up, of let go':>18s}")
    print("\n".join(loop_lines), flush=True)
  if hold_lines:
    if unlatched_seen:
      print("\n(no latch: in the table below, 'latched' means w reached 1 at some step, the backup fully in control there; "
            "w may fall back below 1 afterwards)")
    print(f"\nthe hold (the switch never lets go), per robot group: latched (w reached 1 at some step), latched after the "
          f"first second (not a start already over the line), latched before any "
          f"forbidden touch, kept in the stance to the end (latched, in the three-point stance the whole last second, centre of "
          f"mass under 0.2 m/s, no forbidden touch in the run), a forbidden touch before the latch (too late), a forbidden "
          f"touch at or after the latch (the backup policy dropped it), the median time from the start to the latch:")
    print(f"{'controller':10s} {'clips':6s} {'start':9s} {'robots':>7s} {'latched':>10s} {'after 1 s':>13s} {'latched before touch':>20s} "
          f"{'kept in stance to end':>21s} {'touch before':>15s} {'touch after':>14s} {'median s to latch':>14s}")
    print("\n".join(hold_lines), flush=True)


if __name__ == "__main__":
  main()
