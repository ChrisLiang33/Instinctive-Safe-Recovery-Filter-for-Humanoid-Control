"""Label states for the safety map by rolling out the frozen backup policy from them in the simulator.

A state is safe (h <= 0) when the backup policy catches the robot from it: no forbidden contact on the way, and the
three-point stance held still at the end. This is the safe set of a backup control barrier function.

collect    gather states: each --source policy runs from random clip moments, and the states are kept every --every
           steps until the robot's first forbidden contact. --low starts only on the clips' squats and bends.
label      roll out the backup policy for --horizon s from each state, on the nominal robot and floor, and label it.
lookahead  the same, but the tracker drives first for --lookahead s, so h says whether a hand-over a moment later still
           catches the robot; --lag-ms draws a loop delay per state. The released labels come from this mode: 0.16 s of
           tracker, 4 s of backup, 0 to 30 ms of delay, and the --cbvf values that cbvf_targets.py turns into targets.
tips       write planner states of tipping robots (planner/python/tip_starts_training.py) as a pool of states.
video      film the backup policy from chosen tips, with the h of a map printed on each frame.

The label uses the forbidden clearance, the larger of the two floor gaps (floor_gap.py), which is <= 0 in a forbidden
contact:
  caught     h = -(the smallest clearance of the run), in m
  touched    h = K_TOUCH / t for a first forbidden contact after t seconds
  neither    no contact, but the stance is not held at the end: h = K_TOUCH / (length of the run)

The name of a source matters: in lookahead, the backup policy itself drives states from a source whose name starts with
"backup", and check.py treats the names it lists as ordinary motion. collect, label, lookahead and tips read a --map
only for its input columns, not its h, so blank_map.py's file will do.

    L="python -m safe_recovery.safety_map.label"
    $L collect clips.npz --map blank.pt --source tracker=tracker.pt --source backup=backup.pt --out pool.npz
    $L tips clips.npz tips.csv --labels tips_meta.csv --map blank.pt --out tips_pool.npz
    $L lookahead clips.npz pool.npz --map blank.pt --policy backup.pt --tracker tracker.pt --lookahead 0.16 --lag-ms 0:30 \
        --cbvf 1.5 --cbvf-cap 0.05 --cbvf-body-cap 0.2 --out labels.npz         (--all for the tips pool)
"""
import argparse
import math
import os


K_TOUCH = 0.1          # m s: an unsafe label is K_TOUCH over the time to the first forbidden contact
HOLD = 1.0             # s: the stance must be held this long at the end of a run
STILL = 0.2            # m/s: and the centre of mass must be slower than this
BANDS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 9.0)     # m: the pelvis heights that bound the bands states are picked from


def make_env(stance, motion, map_path, robots, seed, seconds, play, render=False, low=False, guide=False, cfg_hook=None):
  """The simulator with the backup policy's inputs (stance=True) or the tracker's (stance=False; guide=True adds the
  backup's inputs as a second observation group). No pushes, no randomized robot, and no end at a forbidden contact, so a
  run goes on for its full length. cfg_hook can change the config before the environment is built."""
  from dataclasses import asdict
  from safe_recovery.robot import g1_ball
  from safe_recovery.backup.stance_env import stance_env_cfg
  from safe_recovery.tracker.train import filter_env_cfg
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  if stance:
    cfg = stance_env_cfg(motion, map_path, play=play, floor_end=False)
  else:
    cfg, _ = filter_env_cfg(motion, map_path, play=play)
    if guide:                                  # the backup policy's inputs too, for the look-ahead
      from safe_recovery.tracker.switch import add_guide_obs
      add_guide_obs(cfg)
  cmd = cfg.commands["motion"]
  cmd.hold_at_end = True
  cmd.sampling_mode = "uniform"
  cmd.off_floor_starts = True
  cmd.low_or_bent_starts = low
  cfg.terminations.pop("floor_touch", None)
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  cfg.scene.num_envs = robots
  cfg.seed = seed
  cfg.episode_length_s = seconds + 10.0
  if render:
    cfg.viewer.height, cfg.viewer.width = 480, 720
    cmd.debug_vis = False                     # the backup policy ignores the clip, so do not draw its ghost
  if cfg_hook is not None:
    cfg_hook(cfg)
  print(f"env: {'backup' if stance else 'tracker'} inputs, terminations {list(cfg.terminations)}, events {list(cfg.events)}, "
        f"{robots} robots", flush=True)
  agent = load_rl_cfg(g1_ball.TASK)
  kw = dict(render_mode="rgb_array") if render else {}
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0", **kw), clip_actions=agent.clip_actions)
  return env, agent


def load_policy(env, agent, checkpoint):
  """The mean action of a checkpoint's actor, without noise."""
  from dataclasses import asdict
  from mjlab.rl import MjlabOnPolicyRunner
  runner = MjlabOnPolicyRunner(env, asdict(agent), device="cuda:0")
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  return runner.get_inference_policy(device="cuda:0")


def lag_steps(spec, base):
  """--lag-ms LO:HI as whole physics steps (lo, hi). A physics step is 5 ms."""
  lo, hi = (float(x) for x in spec.split(":"))
  sub = float(base.sim.mj_model.opt.timestep) * 1000.0
  a, b = int(round(lo / sub)), int(round(hi / sub))
  assert abs(a * sub - lo) < 1e-6 and abs(b * sub - hi) < 1e-6 and 0 <= a <= b, f"--lag-ms {spec}: not whole {sub:.0f} ms steps"
  return a, b


def install_lag(base, hi):
  """Delay every motor command by base._srf_lag[robot] physics steps, hi at most (backup/env.py's queue)."""
  import torch
  from safe_recovery.backup.env import add_random_latency
  base._srf_lag = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
  if hi > 0:
    add_random_latency(base, hi)


def read_state(ent):
  """(n, 59): pelvis pose (7) and velocity (6), world axes, then the joint angles and speeds in the simulator's order."""
  import torch
  d = ent.data
  return torch.cat([d.root_link_pose_w, d.root_link_vel_w, d.joint_pos, d.joint_vel], -1)       # 7 + 6 + 23 + 23 = 59


def write_state(env, s):
  """Write simulator states (n, 59) to every robot and return fresh policy inputs."""
  from tensordict import TensorDict
  base = env.unwrapped
  ent = base.scene["robot"]
  ent.write_root_state_to_sim(s[:, :13])
  ent.write_joint_state_to_sim(s[:, 13:36], s[:, 36:59])
  base.sim.forward()
  base.sim.sense()
  return TensorDict(base.observation_manager.compute(update_history=True), batch_size=[base.num_envs])


def tools(base, map_path):
  """The robot entity and what reads it: the map's inputs, the floor gaps, the heights of the stance's points."""
  from safe_recovery.tracker.barrier import MapInSim, StanceParts
  from safe_recovery.safety_map.floor_gap import FloorGap
  ent = base.scene["robot"]
  return ent, MapInSim(base, map_path), FloorGap(ent.body_names, base.device), StanceParts(ent.body_names, base.device)


def in_stance(sp, ent):
  """Which robots are in the three-point stance: both soles and at least one hand ball within 1 cm of the floor."""
  from safe_recovery.tracker.barrier import STANCE_NEAR
  hs = sp.heights(ent)
  return (hs[:, 0] <= STANCE_NEAR) & (hs[:, 1] <= STANCE_NEAR) & (hs[:, 2:].min(-1).values <= STANCE_NEAR)


def collect(a):
  """Run every source policy from clip moments and save the states it visits before a forbidden contact, as a pool."""
  import numpy as np
  import torch
  from safe_recovery.backup.stance_env import is_stance
  out = {k: [] for k in ("state", "f", "clip", "robot", "t", "source", "held", "lean", "frame", "origin", "lag")}
  names = []
  for si, spec in enumerate(a.source):
    name, ck = spec.split("=", 1)
    names.append(name)
    env, agent = make_env(is_stance(ck), a.motion, a.map, a.robots, a.seed + si, a.seconds, play=False, low=a.low)
    policy = load_policy(env, agent, ck)
    base = env.unwrapped
    lo, hi = lag_steps(a.lag_ms, base)
    install_lag(base, hi)
    gen = torch.Generator(device=base.device).manual_seed(a.seed + 1000 * si)
    base._srf_lag[:] = torch.randint(lo, hi + 1, (base.num_envs,), device=base.device, generator=gen)
    lag_ms = base._srf_lag.float() * float(base.sim.mj_model.opt.timestep) * 1000.0
    print(f"source {name}: loop delay {a.lag_ms} ms, mean {float(lag_ms.mean()):.1f} ms", flush=True)
    ent, mis, fg, sp = tools(base, a.map)
    command = base.command_manager.get_term("motion")
    torso = [n.split("/")[-1] for n in ent.body_names].index("torso_link")
    obs = env.get_observations()
    n = base.num_envs
    alive = torch.ones(n, dtype=torch.bool, device=base.device)
    run = torch.zeros(n, dtype=torch.long, device=base.device)
    hold = int(round(HOLD / base.step_dt))
    steps = int(round(a.seconds / base.step_dt))
    kept = 0
    for k in range(steps + 1):
      with torch.inference_mode():
        if k > 0:
          obs, _, _, _ = env.step(policy(obs))
        alive &= fg.of_entity(ent).max(-1).values > 0
        run = torch.where(in_stance(sp, ent), run + 1, torch.zeros_like(run))
        if k % a.every:
          continue
        f = mis.features()
        q = ent.data.body_link_pose_w[:, torso, 3:7]
        lean = torch.rad2deg(torch.arccos((1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0)))
        keep = alive.clone()
        held = (run >= hold) & (f[:, 3:6].norm(dim=-1) < STILL)
        for key, v in (("state", read_state(ent)), ("f", f), ("clip", command.clip_index), ("robot", torch.arange(n, device=base.device)),
                       ("t", torch.full((n,), k * base.step_dt, device=base.device)), ("source", torch.full((n,), si, device=base.device)),
                       ("held", held), ("lean", lean), ("frame", command.time_steps),
                       ("origin", base.scene.env_origins[:, :2]), ("lag", lag_ms)):
          out[key].append(v[keep].cpu().numpy())
        kept += int(keep.sum())
    print(f"source {name}: {kept} states before the first forbidden contact; robots without one {int(alive.sum())} of {n}", flush=True)
    env.close()
  r = {k: np.concatenate(v) for k, v in out.items()}
  r["state"], r["f"], r["t"], r["lean"] = r["state"].astype(np.float32), r["f"].astype(np.float32), r["t"].astype(np.float32), r["lean"].astype(np.float32)
  r["lag"] = r["lag"].astype(np.float32)
  np.savez_compressed(a.out, source_names=np.array(names), clip_names=np.load(a.motion)["clip_names"], **r)
  z = r["state"][:, 2]
  for si, name in enumerate(names):
    s = r["source"] == si
    print(f"{name}: " + ", ".join(f"pelvis {lo:.1f}-{hi:.1f} m {int((s & (z >= lo) & (z < hi)).sum())}" for lo, hi in zip(BANDS[:-1], BANDS[1:]))
          + f"; held stance {int((s & r['held']).sum())}", flush=True)
  print(f"saved {a.out}: {len(z)} states", flush=True)


def choose(pool, total, seed):
  """Draw about `total` states, the same number from every source and pelvis height band, so low states are covered."""
  import numpy as np
  rng = np.random.default_rng(seed)
  z, src = pool["state"][:, 2], pool["source"]
  groups = [(s, lo, hi) for s in np.unique(src) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
  q = total // len(groups)
  pick = []
  for s, lo, hi in groups:
    idx = np.flatnonzero((src == s) & (z >= lo) & (z < hi))
    take = rng.choice(idx, size=min(q, len(idx)), replace=False) if len(idx) else idx
    pick.append(take)
    print(f"  source {pool['source_names'][s]}, pelvis {lo:.1f}-{hi:.1f} m: {len(take)} of {len(idx)}", flush=True)
  return np.sort(np.concatenate(pick))


def merge(paths):
  """Several pools as one. The sources are renumbered, which keeps the robots of different pools apart."""
  import numpy as np
  if len(paths) == 1:
    return dict(np.load(paths[0]))
  ps = [dict(np.load(p)) for p in paths]
  assert all((p["clip_names"] == ps[0]["clip_names"]).all() for p in ps), "the pools were made with different clips"
  out, off = {}, 0
  for p in ps:
    p["source"] = p["source"] + off
    off += len(p["source_names"])
  common = [k for k in ps[0] if all(k in p for p in ps)]
  dropped = sorted({k for p in ps for k in p} - set(common))
  if dropped:
    print(f"merge: not in every pool, left out: {dropped}", flush=True)
  for k in common:
    if k == "clip_names":
      out[k] = ps[0][k]
    else:
      out[k] = np.concatenate([p[k] for p in ps])
  return out


def label(a):
  """Label each state by a run of the backup policy alone."""
  import numpy as np
  import torch
  pool = merge(a.pool)
  pick = np.arange(len(pool["state"])) if a.all else choose(pool, a.pick, a.seed)
  print(f"labelling {len(pick)} states", flush=True)
  env, agent = make_env(True, a.motion, a.map, a.robots, a.seed, a.horizon, play=True)
  policy = load_policy(env, agent, a.policy)
  base = env.unwrapped
  ent, mis, fg, sp = tools(base, a.map)
  n, dt = base.num_envs, base.step_dt
  steps, hold = int(round(a.horizon / dt)), int(round(HOLD / dt))
  S = torch.as_tensor(pool["state"][pick], device=base.device)
  F0 = torch.as_tensor(pool["f"][pick], device=base.device)
  res = {k: [] for k in ("f", "clear", "first", "held", "speed", "end_stance", "landings")}
  worst = 0.0
  for b0 in range(0, len(pick), n):
    s = S[b0:b0 + n]
    m = len(s)
    if m < n:
      s = torch.cat([s, s[-1:].expand(n - m, -1)])
    with torch.inference_mode():
      env.reset()
      obs = write_state(env, s)
      f = mis.features()
      worst = max(worst, float((f[:m, :33] - F0[b0:b0 + m, :33]).abs().max()))
      clear = fg.of_entity(ent).max(-1).values
      first = torch.full((n,), -1, dtype=torch.long, device=base.device)
      run = torch.zeros(n, dtype=torch.long, device=base.device)
      up = torch.zeros((n, 2), dtype=torch.bool, device=base.device)        # soles lifted above 3 cm and not yet back within 2 cm
      landings = torch.zeros(n, dtype=torch.long, device=base.device)      # how often a lifted sole came down again
      for k in range(steps):
        obs, _, _, _ = env.step(policy(obs))
        g = fg.of_entity(ent).max(-1).values
        clear = torch.minimum(clear, g)
        first = torch.where((g <= 0) & (first < 0), torch.full_like(first, k + 1), first)
        run = torch.where(in_stance(sp, ent), run + 1, torch.zeros_like(run))
        hs = sp.heights(ent)[:, :2]
        landings += (up & (hs <= 0.02) & (first < 0).unsqueeze(-1)).sum(-1)
        up = torch.where(hs > 0.03, torch.ones_like(up), torch.where(hs <= 0.02, torch.zeros_like(up), up))
      speed = mis.features()[:, 3:6].norm(dim=-1)
    held = (first < 0) & (run >= hold) & (speed < STILL)
    for key, v in (("f", f), ("clear", clear), ("first", first), ("held", held), ("speed", speed), ("end_stance", run >= hold), ("landings", landings)):
      res[key].append(v[:m].cpu().numpy())
    print(f"  {b0 + m} of {len(pick)}: caught so far {np.concatenate(res['held']).mean():.3f}", flush=True)
  env.close()
  r = {k: np.concatenate(v) for k, v in res.items()}
  t_touch = np.where(r["first"] > 0, r["first"] * dt, np.nan)
  h = np.where(r["held"], -r["clear"], np.where(r["first"] > 0, K_TOUCH / np.nan_to_num(t_touch, nan=1.0), K_TOUCH / a.horizon))
  neither = ~r["held"] & (r["first"] < 0)
  clip = pool["clip"][pick]
  names = [str(c) for c in pool["clip_names"]]
  episode = pool["source"][pick].astype(np.int64) * 1_000_000 + pool["robot"][pick].astype(np.int64)
  extra = {k: pool[k][pick] for k in ("tip", "planner_safe") if k in pool}       # for tips: the angle and the planner's verdict
  np.savez_compressed(a.out, **extra, f=r["f"].astype(np.float32), h=h, kind=np.where(h <= 0, "safe", "unsafe"), episode=episode,
                      clip=np.array([names[c] for c in clip]), snapshot=np.round(pool["t"][pick] / dt).astype(np.int64),
                      source=pool["source"][pick], source_names=pool["source_names"], z=pool["state"][pick, 2], lean=pool["lean"][pick],
                      held_start=pool["held"][pick], fall=np.array([names[c].startswith("fallAndGetUp") for c in clip]),
                      t_touch=t_touch, clear=r["clear"], held=r["held"], end_stance=r["end_stance"], speed_end=r["speed"], landings=r["landings"], pick=pick,
                      state=pool["state"][pick])
  print(f"a sole lifted more than 3 cm and came down again before any forbidden contact: {(r['landings'] > 0).mean():.3f} of all, {(r['landings'][r['held']] > 0).mean() if r['held'].any() else float('nan'):.3f} of the caught", flush=True)
  print(f"the written state against the recorded one: map inputs differ by at most {worst:.2e}", flush=True)
  print(f"{len(h)} labels: caught {r['held'].mean():.3f} (h from {h[r['held']].min():+.3f} to {h[r['held']].max():+.3f}, median {np.median(h[r['held']]):+.3f}), "
        f"touched {(r['first'] > 0).mean():.3f} (median time {np.nanmedian(t_touch):.2f} s), neither {neither.mean():.3f}", flush=True)
  for si, name in enumerate(pool["source_names"]):
    s = pool["source"][pick] == si
    if s.any():
      z = pool["state"][pick, 2]
      print(f"  {name}: caught {r['held'][s].mean():.3f}; " + ", ".join(
        f"{lo:.1f}-{hi:.1f} m {r['held'][s & (z >= lo) & (z < hi)].mean():.2f}" for lo, hi in zip(BANDS[:-1], BANDS[1:]) if (s & (z >= lo) & (z < hi)).any()), flush=True)
  print(f"saved {a.out}", flush=True)


def standing_frame(motion):
  """A stand-still command for states without a clip (the tips). It is the last frame of the clip whose last second is
  the stillest with the pelvis at 0.7 m or higher; hold_at_end keeps the command on that frame."""
  import numpy as np
  d = np.load(motion)
  fps = int(round(float(d["fps"][0])))
  z, v = d["body_pos_w"][:, 0, 2], np.linalg.norm(d["body_lin_vel_w"][:, 0], axis=-1)
  best = None
  for e in np.unique(d["frame_end"]):
    a = int(e) - fps
    if a < 0 or d["frame_clip"][a] != d["frame_clip"][int(e) - 1] or z[a:e].min() < 0.7:
      continue
    if best is None or v[a:e].mean() < best[0]:
      best = (float(v[a:e].mean()), int(e) - 1)
  assert best is not None, "no clip ends standing"
  name = str(d["clip_names"][d["frame_clip"][best[1]]])
  print(f"the stand-still command: the last frame of {name} (frame {best[1]}, pelvis {z[best[1]]:.2f} m, last second's mean speed {best[0]:.3f} m/s)", flush=True)
  return best[1]


def label_lookahead(a):
  """Look-ahead labels: the policy that drives the robot at run time goes on for --lookahead s, then the backup policy
  (--policy) takes over for --horizon s. The run is judged as in label(), the look-ahead included.

  Who drives the look-ahead depends on where the state comes from:
    a source whose name starts with "backup"   the backup policy, since the latch would keep it in charge there
    any other source                           the tracker (--tracker), following the state's clip from the state's frame
    a state without a clip (the tips)          the tracker, with a stand-still command (standing_frame)
  The map's inputs are the robot's own state only; the clip feeds nothing but the tracker."""
  import numpy as np
  import torch
  from safe_recovery.tracker.barrier import FrozenActor
  pool = merge(a.pool)
  pick = np.arange(len(pool["state"])) if a.all else choose(pool, a.pick, a.seed)
  print(f"look-ahead labelling {len(pick)} states, {a.lookahead} s look-ahead, then the backup policy for {a.horizon} s", flush=True)
  env, agent = make_env(False, a.motion, a.map, a.robots, a.seed, a.horizon + a.lookahead + 1.0, play=True, guide=True)
  tracker = load_policy(env, agent, a.tracker)
  base = env.unwrapped
  frozen = FrozenActor(a.policy, base.device)
  command = base.command_manager.get_term("motion")
  ent, mis, fg, sp = tools(base, a.map)
  n, dt = base.num_envs, base.step_dt
  ahead, steps, hold = int(round(a.lookahead / dt)), int(round(a.horizon / dt)), int(round(HOLD / dt))
  lo, hi = lag_steps(a.lag_ms, base)
  install_lag(base, hi)
  sub_ms = float(base.sim.mj_model.opt.timestep) * 1000.0
  lag = np.random.default_rng(a.seed + 99).integers(lo, hi + 1, len(pick))
  LAG = torch.as_tensor(lag, device=base.device)
  print(f"loop delay {a.lag_ms} ms in every rollout: {', '.join(f'{k * sub_ms:.0f} ms {int((lag == k).sum())}' for k in range(lo, hi + 1))}", flush=True)
  src_names = [str(x) for x in pool["source_names"]]
  by_stance = np.array([src_names[si].startswith("backup") for si in pool["source"][pick]])
  stand = standing_frame(a.motion)
  frame = pool["frame"][pick].astype(np.int64) if "frame" in pool else np.full(len(pick), -1, np.int64)
  no_clip = frame < 0
  frame = np.where(no_clip, stand, frame)
  origin = pool["origin"][pick].astype(np.float32) if "origin" in pool else None
  print(f"look-ahead driver: the backup policy for {int(by_stance.sum())}, the tracker on its clip for {int((~by_stance & ~no_clip).sum())}, "
        f"the tracker standing still for {int((~by_stance & no_clip).sum())}; {ahead} steps of {dt} s", flush=True)
  S = torch.as_tensor(pool["state"][pick], device=base.device)
  F0 = torch.as_tensor(pool["f"][pick], device=base.device)
  FR = torch.as_tensor(frame, device=base.device)
  HS = torch.as_tensor(by_stance, device=base.device)
  OR = torch.as_tensor(origin, device=base.device) if origin is not None else None
  res = {k: [] for k in ("f", "clear", "first", "held", "speed", "end_stance", "landings")}
  gammas = [float(x) for x in a.cbvf.split(",") if x.strip()]      # 1/s: one CBVF value per gamma
  for g_ in gammas:
    res[f"cbvf_{g_:g}"] = []
    res[f"cbvf_body_{g_:g}"] = []
  worst = 0.0
  for b0 in range(0, len(pick), n):
    s, fr, hs_ = S[b0:b0 + n].clone(), FR[b0:b0 + n], HS[b0:b0 + n]
    m = len(s)
    if m < n:
      s = torch.cat([s, s[-1:].expand(n - m, -1)])
      fr = torch.cat([fr, fr[-1:].expand(n - m)])
      hs_ = torch.cat([hs_, hs_[-1:].expand(n - m)])
    lg = LAG[b0:b0 + n]
    base._srf_lag[:] = torch.cat([lg, lg[-1:].expand(n - m)]) if m < n else lg
    if OR is not None:                         # each robot has its own square of the floor: move the pose to this one's
      o = OR[b0:b0 + n]
      o = torch.cat([o, o[-1:].expand(n - m, -1)]) if m < n else o
      s[:, :2] += base.scene.env_origins[:, :2] - o
    with torch.inference_mode():
      env.reset()
      command.time_steps[:] = fr
      obs = write_state(env, s)
      f = mis.features()
      worst = max(worst, float((f[:m, :33] - F0[b0:b0 + m, :33]).abs().max()))
      clear = fg.of_entity(ent).max(-1).values
      cb = {g_: clear.clamp(max=a.cbvf_cap).clone() for g_ in gammas}   # B = min over tau of e^(gamma tau) min(clearance, cap), at tau = 0
      if gammas:
        # The body clearance leaves out the ankle linkage braces. They sit 3 to 4 cm above the floor on a planted foot,
        # so with them the clearance never reads more than that in a normal stance.
        body = torch.tensor(["linkage_brace" not in nm for nm in fg.names], device=base.device)
        rb, mb = fg.rule & body, fg.mirror & body

        def body_clear():
          pose = ent.data.body_link_pose_w
          low = fg.lows(pose[..., :3], pose[..., 3:7])
          inf = torch.full_like(low, float("inf"))
          return torch.maximum(torch.where(rb, low, inf).min(-1).values, torch.where(mb, low, inf).min(-1).values)
        bcap = a.cbvf_body_cap if a.cbvf_body_cap > 0 else a.cbvf_cap
        lb0 = body_clear().clamp(max=bcap)
        lb_decay = {g_: lb0.clone() for g_ in gammas}
      first = torch.full((n,), -1, dtype=torch.long, device=base.device)
      run = torch.zeros(n, dtype=torch.long, device=base.device)
      up = torch.zeros((n, 2), dtype=torch.bool, device=base.device)
      landings = torch.zeros(n, dtype=torch.long, device=base.device)
      for k in range(ahead + steps):
        ref = frozen(obs["guide"])
        act = torch.where(hs_.unsqueeze(-1), ref, tracker(obs)) if k < ahead else ref
        obs, _, _, _ = env.step(act)
        if b0 == 0 and k in (0, ahead - 1):        # does the tracker pick up its clip where the state was?
          sel = ~hs_[:m]
          if bool(sel.any()):
            print(f"  check, first batch, step {k + 1}, the {int(sel.sum())} robots the tracker drives: joint error "
                  f"{float(command.metrics['error_joint_pos'][:m][sel].mean()):.3f} rad, anchor turn error "
                  f"{float(command.metrics['error_anchor_rot'][:m][sel].mean()):.3f}", flush=True)
        g = fg.of_entity(ent).max(-1).values
        clear = torch.minimum(clear, g)
        if gammas:
          lb = body_clear().clamp(max=bcap)
        for g_ in gammas:
          cb[g_] = torch.minimum(cb[g_], math.exp(g_ * (k + 1) * dt) * g.clamp(max=a.cbvf_cap))
          lb_decay[g_] = torch.minimum(lb_decay[g_], math.exp(g_ * (k + 1) * dt) * lb)
        first = torch.where((g <= 0) & (first < 0), torch.full_like(first, k + 1), first)
        run = torch.where(in_stance(sp, ent), run + 1, torch.zeros_like(run))
        hts = sp.heights(ent)[:, :2]
        landings += (up & (hts <= 0.02) & (first < 0).unsqueeze(-1)).sum(-1)
        up = torch.where(hts > 0.03, torch.ones_like(up), torch.where(hts <= 0.02, torch.zeros_like(up), up))
      speed = mis.features()[:, 3:6].norm(dim=-1)
    held = (first < 0) & (run >= hold) & (speed < STILL)
    for key, v in (("f", f), ("clear", clear), ("first", first), ("held", held), ("speed", speed), ("end_stance", run >= hold), ("landings", landings)):
      res[key].append(v[:m].cpu().numpy())
    for g_ in gammas:
      res[f"cbvf_{g_:g}"].append(cb[g_][:m].cpu().numpy())
      res[f"cbvf_body_{g_:g}"].append(lb_decay[g_][:m].cpu().numpy())
    print(f"  {b0 + m} of {len(pick)}: caught so far {np.concatenate(res['held']).mean():.3f}", flush=True)
  env.close()
  r = {k: np.concatenate(v) for k, v in res.items()}
  total = a.lookahead + a.horizon
  t_touch = np.where(r["first"] > 0, r["first"] * dt, np.nan)
  h = np.where(r["held"], -r["clear"], np.where(r["first"] > 0, K_TOUCH / np.nan_to_num(t_touch, nan=1.0), K_TOUCH / total))
  neither = ~r["held"] & (r["first"] < 0)
  clip = pool["clip"][pick]
  names = [str(c) for c in pool["clip_names"]]
  episode = pool["source"][pick].astype(np.int64) * 1_000_000 + pool["robot"][pick].astype(np.int64)
  extra = {k: pool[k][pick] for k in ("tip", "planner_safe") if k in pool}
  np.savez_compressed(a.out, **extra, f=r["f"].astype(np.float32), h=h, kind=np.where(h <= 0, "safe", "unsafe"), episode=episode,
                      clip=np.array([names[c] for c in clip]), snapshot=np.round(pool["t"][pick] / dt).astype(np.int64),
                      source=pool["source"][pick], source_names=pool["source_names"], z=pool["state"][pick, 2], lean=pool["lean"][pick],
                      held_start=pool["held"][pick], fall=np.array([names[c].startswith("fallAndGetUp") for c in clip]),
                      t_touch=t_touch, clear=r["clear"], held=r["held"], end_stance=r["end_stance"], speed_end=r["speed"], landings=r["landings"], pick=pick,
                      state=pool["state"][pick], lookahead=np.array([a.lookahead]), lag=(lag * sub_ms).astype(np.float32), driver=np.where(by_stance, "backup", np.where(no_clip, "tracker_stand", "tracker_clip")),
                      **{k: r[k].astype(np.float32) for k in r if k.startswith("cbvf_")}, cbvf_cap=np.array([a.cbvf_cap]),
                      cbvf_body_cap=np.array([a.cbvf_body_cap if a.cbvf_body_cap > 0 else a.cbvf_cap]))
  print(f"the written state against the recorded one: map inputs differ by at most {worst:.2e}", flush=True)
  hc = h[r["held"]]                            # may be empty
  span = f"h from {hc.min():+.3f} to {hc.max():+.3f}, median {np.median(hc):+.3f}" if len(hc) else "none caught"
  touched = f"median time {np.nanmedian(t_touch):.2f} s" if np.isfinite(t_touch).any() else "none touched"
  print(f"{len(h)} labels: caught {r['held'].mean():.3f} ({span}), touched {(r['first'] > 0).mean():.3f} ({touched}), "
        f"neither {neither.mean():.3f}", flush=True)
  if hi > lo:
    print("  caught by loop delay: " + ", ".join(f"{k * sub_ms:.0f} ms {r['held'][lag == k].mean():.3f}" for k in range(lo, hi + 1)), flush=True)
  for si, name in enumerate(pool["source_names"]):
    s = pool["source"][pick] == si
    if s.any():
      z = pool["state"][pick, 2]
      print(f"  {name}: caught {r['held'][s].mean():.3f}; " + ", ".join(
        f"{lo:.1f}-{hi:.1f} m {r['held'][s & (z >= lo) & (z < hi)].mean():.2f}" for lo, hi in zip(BANDS[:-1], BANDS[1:]) if (s & (z >= lo) & (z < hi)).any()), flush=True)
  print(f"saved {a.out}", flush=True)


def quat_of(R):
  """(n, 3, 3) rotation matrices -> (n, 4) w x y z."""
  import numpy as np
  out = []
  for M in R:
    t = np.trace(M)
    if t > 0:
      s = 2.0 * np.sqrt(t + 1.0)
      q = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
    else:
      i = int(np.argmax(np.diag(M)))
      j, k = (i + 1) % 3, (i + 2) % 3
      s = 2.0 * np.sqrt(1.0 + M[i, i] - M[j, j] - M[k, k])
      q = [0.0, 0.0, 0.0, 0.0]
      q[0] = (M[k, j] - M[j, k]) / s
      q[1 + i] = 0.25 * s
      q[1 + j] = (M[j, i] + M[i, j]) / s
      q[1 + k] = (M[k, i] + M[i, k]) / s
    out.append(np.array(q) / np.linalg.norm(q))
  return np.array(out)


def tips(a):
  """Write planner states (58 numbers: features.py's x35, then the joint speeds) as simulator states. The pose and joints
  go in as given. The pelvis's velocity is solved, by a 6 x 6 linear system per state, so that the momentum of the
  simulator's robot matches the planner's."""
  import csv
  import numpy as np
  import torch
  from safe_recovery.safety_map.features import JOINTS, features, zyx
  from safe_recovery.safety_map.floor_gap import FLOOR_SHIFT
  x = np.loadtxt(a.tips, delimiter=",", skiprows=1, ndmin=2)
  n = len(x)
  env, agent = make_env(True, a.motion, a.map, n, 0, 1.0, play=True)
  base = env.unwrapped
  ent, mis, fg, sp = tools(base, a.map)
  names = [j.removesuffix("_joint") for j in ent.joint_names]
  jidx = [names.index(j) for j in JOINTS]
  s = torch.zeros(n, 59, dtype=torch.float32, device=base.device)
  s[:, 0:3] = torch.as_tensor(np.stack([x[:, 6], x[:, 7], x[:, 8] - FLOOR_SHIFT], -1), device=base.device)
  s[:, 3:7] = torch.as_tensor(quat_of(zyx(x[:, 9], x[:, 10], x[:, 11])), device=base.device)
  ji = torch.as_tensor(jidx, device=base.device)
  s[:, 13 + ji] = torch.as_tensor(x[:, 12:35], dtype=torch.float32, device=base.device)
  s[:, 36 + ji] = torch.as_tensor(x[:, 35:58], dtype=torch.float32, device=base.device)
  target = torch.as_tensor(features(x[:, :35]), dtype=torch.float32, device=base.device)
  with torch.inference_mode():
    env.reset()
    write_state(env, s)
    f0 = mis.features()[:, 3:9].clone()
    A = torch.zeros(n, 6, 6, device=base.device)
    for j in range(6):
      sj = s.clone()
      sj[:, 7 + j] = 1.0
      write_state(env, sj)
      A[:, :, j] = mis.features()[:, 3:9] - f0
    s[:, 7:13] = torch.linalg.solve(A, (target[:, 3:9] - f0).unsqueeze(-1)).squeeze(-1)
    write_state(env, s)
    f = mis.features()
  err = (f[:, :33] - target).abs().max(0).values
  print(f"tips: the written state's map inputs against the planner's: gravity {float(err[0:3].max()):.1e}, momentum {float(err[3:9].max()):.1e}, "
        f"height {float(err[9]):.1e}, joints {float(err[10:33].max()):.1e}; floor gaps {f[:, 33].cpu().numpy().round(3)}", flush=True)
  env.close()
  lab = list(csv.DictReader(open(a.labels))) if a.labels else [{"tip": str(i)} for i in range(n)]
  np.savez_compressed(a.out, state=s.cpu().numpy(), f=f.cpu().numpy(), clip=np.zeros(n, np.int64), clip_names=np.array(["tips"]),
                      robot=np.arange(n), t=np.zeros(n, np.float32), source=np.zeros(n, np.int64), source_names=np.array(["tips"]),
                      held=np.zeros(n, bool), lean=np.zeros(n, np.float32), tip=np.array([int(r["tip"]) for r in lab]),
                      planner_safe=np.array([r.get("safe", "") == "True" for r in lab]))
  print(f"saved {a.out}", flush=True)


def video(a):
  """Film the backup policy from the tips of a pool, one after another."""
  import mediapy
  import numpy as np
  import torch
  from PIL import Image, ImageDraw
  pool = np.load(a.pool)
  want = [int(t) for t in a.angles.split(",")]
  env, agent = make_env(True, a.motion, a.map, 1, 0, a.seconds, play=True, render=True)
  policy = load_policy(env, agent, a.policy)
  base = env.unwrapped
  ent, mis, fg, sp = tools(base, a.map)
  frames = []
  for tip in want:
    i = int(np.flatnonzero(pool["tip"] == tip)[0])
    s = torch.as_tensor(pool["state"][i:i + 1], device=base.device)
    with torch.inference_mode():
      env.reset()
      obs = write_state(env, s)
    touched = False
    for k in range(int(round(a.seconds / base.step_dt))):
      with torch.inference_mode():
        h = float(mis.map(mis.features())[0])
        g = float(fg.of_entity(ent).max(-1).values[0])
        st = bool(in_stance(sp, ent)[0])
      touched |= g <= 0
      img = Image.fromarray(base.render())
      d = ImageDraw.Draw(img)
      d.text((12, 10), f"backup policy from a {tip} degree forward tip", fill=(255, 255, 255))
      d.text((12, 26), f"new map h = {h:+.2f}  " + ("safe" if h <= 0 else "UNSAFE"), fill=(120, 230, 120) if h <= 0 else (255, 90, 90))
      d.text((12, 42), "A FORBIDDEN PART TOUCHED THE FLOOR" if touched else "no forbidden part on the floor", fill=(255, 90, 90) if touched else (120, 230, 120))
      d.text((12, 58), "THREE-POINT STANCE" if st else "", fill=(120, 200, 255))
      d.text((12, 74), f"t = {k * base.step_dt:4.1f} s   simulation", fill=(200, 200, 200))
      frames.append(np.asarray(img))
      with torch.inference_mode():
        obs, _, _, _ = env.step(policy(obs))
  env.close()
  mediapy.write_video(a.out, frames, fps=50)
  print(f"wrote {a.out}: {len(frames)} frames", flush=True)


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)
  c = sub.add_parser("collect")
  c.add_argument("motion", help="the motion clips, joined into one .npz")
  c.add_argument("--map", required=True, help="a saved map; only its input columns are used")
  c.add_argument("--out", required=True, help="the pool of states to write (.npz)")
  c.add_argument("--source", action="append", required=True, help="name=checkpoint; give it once per policy")
  c.add_argument("--robots", type=int, default=4096)
  c.add_argument("--seconds", type=float, default=10.0, help="length of each run")
  c.add_argument("--every", type=int, default=10, help="keep a state every this many control steps (0.02 s each)")
  c.add_argument("--seed", type=int, default=11)
  c.add_argument("--low", action="store_true", help="start only on clip moments with a low pelvis or a leaning torso")
  c.add_argument("--lag-ms", default="0:0", help="LO:HI, a loop delay per robot drawn evenly in whole 5 ms steps")
  lb = sub.add_parser("label")
  lb.add_argument("motion", help="the motion clips, joined into one .npz")
  lb.add_argument("pool", nargs="+", help="one or more pools written by collect or tips")
  lb.add_argument("--map", required=True, help="a saved map; only its input columns are used")
  lb.add_argument("--policy", required=True, help="the backup policy's checkpoint")
  lb.add_argument("--out", required=True, help="the labels to write (.npz)")
  lb.add_argument("--pick", type=int, default=150000, help="how many states to draw, evenly over source and pelvis height")
  lb.add_argument("--all", action="store_true", help="label every state of the pool instead")
  lb.add_argument("--horizon", type=float, default=4.0, help="s: length of the backup's run")
  lb.add_argument("--robots", type=int, default=4096)
  lb.add_argument("--seed", type=int, default=5)
  la = sub.add_parser("lookahead")
  la.add_argument("motion", help="the motion clips, joined into one .npz")
  la.add_argument("pool", nargs="+", help="one or more pools written by collect or tips")
  la.add_argument("--map", required=True, help="a saved map; only its input columns are used")
  la.add_argument("--policy", required=True, help="the backup policy's checkpoint, which takes over after the look-ahead")
  la.add_argument("--tracker", required=True, help="the tracker's checkpoint, which drives the look-ahead")
  la.add_argument("--lookahead", type=float, default=0.35, help="s: how long the tracker drives first")
  la.add_argument("--out", required=True, help="the labels to write (.npz)")
  la.add_argument("--pick", type=int, default=150000, help="how many states to draw, evenly over source and pelvis height")
  la.add_argument("--all", action="store_true", help="label every state of the pool instead")
  la.add_argument("--horizon", type=float, default=4.0, help="s: length of the backup's run")
  la.add_argument("--robots", type=int, default=4096)
  la.add_argument("--seed", type=int, default=5)
  la.add_argument("--lag-ms", default="0:0", help="LO:HI, a loop delay per state drawn evenly in whole 5 ms steps")
  la.add_argument("--cbvf", default="", help="gammas (1/s), comma separated: also save cbvf_<gamma>, the minimum over the run of "
                  "e^(gamma tau) min(clearance, --cbvf-cap), and cbvf_body_<gamma>, the same without the ankle braces")
  la.add_argument("--cbvf-cap", type=float, default=0.05, help="m: the clearance's cap in cbvf_<gamma>")
  la.add_argument("--cbvf-body-cap", type=float, default=0.0, help="m: the clearance's cap in cbvf_body_<gamma> (0: the same as --cbvf-cap)")
  t = sub.add_parser("tips")
  t.add_argument("motion", help="the motion clips, joined into one .npz")
  t.add_argument("tips", help="planner states as .csv (x0..x34, v0..v22)")
  t.add_argument("--labels", default="", help="a .csv with a row per tip: its angle (tip) and, if there is one, the planner's verdict (safe)")
  t.add_argument("--map", required=True, help="a saved map; only its input columns are used")
  t.add_argument("--out", required=True, help="the pool of states to write (.npz)")
  v = sub.add_parser("video")
  v.add_argument("motion", help="the motion clips, joined into one .npz")
  v.add_argument("pool", help="a pool written by tips")
  v.add_argument("--map", required=True, help="the map whose h is printed on the frames")
  v.add_argument("--policy", required=True, help="the backup policy's checkpoint")
  v.add_argument("--out", required=True, help="the movie to write (.mp4)")
  v.add_argument("--angles", default="20,35,50,60", help="the tips to film, by angle in degrees")
  v.add_argument("--seconds", type=float, default=3.0, help="length of each tip's run")
  a = ap.parse_args()
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  dict(collect=collect, label=label, lookahead=label_lookahead, tips=tips, video=video)[a.cmd](a)


if __name__ == "__main__":
  main()
