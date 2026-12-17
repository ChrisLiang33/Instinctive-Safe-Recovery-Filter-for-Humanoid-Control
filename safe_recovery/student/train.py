"""Distils the teacher into the sensor-only student (student/policy.py) with DAgger.

The teacher is the frozen tracker, safety map and backup policy, blended from h = --blend to 0 with a held latch.

Every tick, for every robot:
  1. The student reads its noisy 5-tick window and the latch bit and gives (action, h).
  2. The label is the teacher's action for that bit: the backup policy's once the bit is 1, else
     (1 - w) * tracker + w * backup with w from the safety map. The label for h is the map's h, clipped to +-0.25.
  3. Each episode is driven by the teacher with probability beta, else by the student. On a teacher-driven robot the map
     sets the latch bit and the motors get the label. On a student-driven robot the student's own h sets the bit and the
     motors get the student's action.
beta is 1 for --beta-hold iterations, then falls linearly to 0 at --beta-zero.

Episodes start at a moment of the joined clips: --fall-share of them around a fall, --hard-share around a squat, lunge
or jump (the moments evaluation/hard_commands.py finds, shifted by up to 0.3 s), the rest at random. --push-share of
them get one push on the torso: 100 to 350 N for 0.2 s in any horizontal direction, 1 to 8 s in. An episode ends after
--episode s, or --after-latch s after its latch, so held stances do not fill the data. The robots are randomized with
add_dr of student/harvest.py.

Every tick goes into a replay buffer on the GPU. After --ticks ticks come --grad-steps Adam steps on the mean squared
action error plus the mean squared error of 10 h, which brings the two terms to a similar size.

    python -m safe_recovery.student.train <joined.npz> --map <map.pt> --driver <tracker.pt> --backup <backup.pt> \
        --out <run folder>

Writes args.json, log.txt and student_<iteration>.pt into the run folder.
Set MUJOCO_GL=egl on a machine without a display.
"""
import argparse
import json
import math
import os
import time

import numpy as np

PUSH_N = (100.0, 350.0)                        # N
PUSH_S = 0.2                                   # s
PUSH_FROM = (1.0, 8.0)                         # s after the episode's start
JITTER_S = 0.3                                 # s


def hard_starts(motion, body_names):
  """Returns ({kind: start frames}, {kind: number of moments}) for the falls, squats, lunges and jumps in the clips. The
  start frames are every frame within JITTER_S of a moment's start from which the whole run stays inside the clip."""
  from safe_recovery.evaluation.hard_commands import SECONDS, events
  d = np.load(motion)
  fps = int(round(float(d["fps"][0])))
  fc, end = d["frame_clip"], d["frame_end"]
  frames, kinds, _ = events(motion, body_names, 10 ** 6)
  win, j = int(round(SECONDS * fps)), int(round(JITTER_S * fps))
  out = {}
  for s, kd in zip(frames, kinds):
    for t in range(s - j, s + j + 1):
      if 0 <= t and t + win <= len(fc) and fc[t] == fc[s] and t + win <= end[t]:
        out.setdefault(str(kd), []).append(t)
  return {k: np.unique(np.asarray(v)) for k, v in out.items()}, {str(k): int((np.asarray(kinds) == k).sum()) for k in set(kinds)}


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("motion", help="the joined clips (robot/motions.py)")
  ap.add_argument("--map", required=True, help="the safety map")
  ap.add_argument("--driver", required=True, help="the tracker's checkpoint")
  ap.add_argument("--backup", required=True, help="the backup policy's checkpoint")
  ap.add_argument("--blend", type=float, default=-0.03, help="h where the teacher starts to blend in the backup")
  ap.add_argument("--robots", type=int, default=4096)
  ap.add_argument("--iters", type=int, default=2000)
  ap.add_argument("--ticks", type=int, default=24, help="simulation ticks per iteration")
  ap.add_argument("--episode", type=float, default=10.0, help="episode length, s")
  ap.add_argument("--after-latch", type=float, default=3.0, help="an episode ends this long after its latch, s")
  ap.add_argument("--beta-hold", type=int, default=200, help="iterations driven by the teacher alone")
  ap.add_argument("--beta-zero", type=int, default=1000, help="the iteration from which the student drives every new episode")
  ap.add_argument("--fall-share", type=float, default=0.35, help="share of episodes starting around a fall")
  ap.add_argument("--hard-share", type=float, default=0.15, help="share starting around a squat, lunge or jump")
  ap.add_argument("--push-share", type=float, default=0.5, help="share of episodes with a push")
  ap.add_argument("--buffer", type=int, default=4_000_000, help="replay buffer size, robot-ticks (the newest are kept)")
  ap.add_argument("--batch", type=int, default=8192)
  ap.add_argument("--grad-steps", type=int, default=8)
  ap.add_argument("--lr", type=float, default=1e-3, help="falls along a cosine to 1%% of this")
  ap.add_argument("--save-every", type=int, default=250)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", required=True)
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

  from dataclasses import asdict

  import torch
  from safe_recovery.robot import g1_ball
  g1_ball.register()
  from safe_recovery.tracker.barrier import FrozenActor, MapInSim
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from safe_recovery.evaluation.lunge_push import push
  from safe_recovery.student.harvest import add_dr
  from safe_recovery.student.policy import ENCODER, H_CLIP, H_SCALE, HIDDEN, K, NOISE, Sensors, StudentNet, act
  from safe_recovery.tracker.switch import add_guide_obs
  from safe_recovery.student.policy import add_student_obs
  from safe_recovery.tracker.train import filter_env_cfg
  from safe_recovery.backup.env import MAX_LAG, add_random_latency

  torch.manual_seed(a.seed)
  cfg, _ = filter_env_cfg(a.motion, a.map)
  add_guide_obs(cfg)
  add_student_obs(cfg)
  cmd = cfg.commands["motion"]
  cmd.hold_at_end = True
  cmd.sampling_mode = "uniform"
  cfg.terminations.pop("floor_touch", None)
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  add_dr(cfg)
  cfg.scene.num_envs = a.robots
  cfg.seed = a.seed
  cfg.episode_length_s = a.episode
  agent = load_rl_cfg(g1_ball.TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device="cuda:0")
  runner.load(a.driver, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  driver = runner.get_inference_policy(device="cuda:0")
  base = env.unwrapped
  dev = base.device
  add_random_latency(base, MAX_LAG)
  backup = FrozenActor(a.backup, dev)
  mis = MapInSim(base, a.map)
  command = base.command_manager.get_term("motion")
  ent = base.scene["robot"]

  HS, kinds = hard_starts(a.motion, list(ent.body_names))
  FF = torch.as_tensor(HS["fall"], dtype=torch.long, device=dev)
  HF = torch.as_tensor(np.concatenate([HS[k] for k in HS if k != "fall"]), dtype=torch.long, device=dev)
  print(f"start frames: {len(FF)} around the {kinds['fall']} falls, {len(HF)} around the other hard moments {kinds}", flush=True)
  names = [str(c) for c in np.load(a.motion)["clip_names"]]
  fall_clip = torch.tensor([c.startswith("fallAndGetUp") for c in names], device=dev)
  start_kind = torch.zeros(a.robots, dtype=torch.long, device=dev)    # 0 random, 1 fall, 2 squat, lunge or jump
  uniform = command._uniform_sampling

  def mixed(env_ids):
    uniform(env_ids)
    r = torch.rand(len(env_ids), device=dev)
    start_kind[env_ids] = 0
    for kind, pick, frames in ((1, r < a.fall_share, FF), (2, (r >= a.fall_share) & (r < a.fall_share + a.hard_share), HF)):
      if bool(pick.any()):
        ids = env_ids[pick]
        command.time_steps[ids] = frames[torch.randint(len(frames), (len(ids),), device=dev)]
        start_kind[ids] = kind
  command._uniform_sampling = mixed

  n, dt = a.robots, base.step_dt
  sense = Sensors(base, K, noise=True, seed=a.seed + 1)
  n_obs = len(sense.jp)
  net = StudentNet(n_obs, K, 23, HIDDEN).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=a.lr)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.01)
  C = a.buffer
  BX = torch.zeros(C, K, n_obs, dtype=torch.float16, device=dev)
  BB = torch.zeros(C, dtype=torch.bool, device=dev)
  BA = torch.zeros(C, 23, device=dev)
  BH = torch.zeros(C, device=dev)
  filled, head = 0, 0

  def beta(it):
    if it < a.beta_hold:
      return 1.0
    return max(0.0, 1.0 - (it - a.beta_hold) / max(a.beta_zero - a.beta_hold, 1))

  bit = torch.zeros(n, dtype=torch.bool, device=dev)
  teach = torch.ones(n, dtype=torch.bool, device=dev)
  fresh = torch.ones(n, dtype=torch.bool, device=dev)
  k_latch = torch.full((n,), -1, dtype=torch.long, device=dev)
  pushed = torch.zeros(n, dtype=torch.bool, device=dev)
  k_push = torch.zeros(n, dtype=torch.long, device=dev)
  f_push = torch.zeros(n, 3, device=dev)
  dur = int(round(PUSH_S / dt))
  after = int(round(a.after_latch / dt))

  def new_episodes(ids, b):
    if len(ids) == 0:
      return
    bit[ids] = False
    k_latch[ids] = -1
    fresh[ids] = True
    teach[ids] = torch.rand(len(ids), device=dev) < b
    pushed[ids] = torch.rand(len(ids), device=dev) < a.push_share
    k_push[ids] = ((torch.rand(len(ids), device=dev) * (PUSH_FROM[1] - PUSH_FROM[0]) + PUSH_FROM[0]) / dt).long()
    size = torch.rand(len(ids), device=dev) * (PUSH_N[1] - PUSH_N[0]) + PUSH_N[0]
    ang = torch.rand(len(ids), device=dev) * 2 * math.pi
    f_push[ids] = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1) * size[:, None]

  with torch.inference_mode():
    env.reset()
    obs = env.get_observations()
  new_episodes(torch.arange(n, device=dev), 1.0)
  log = open(os.path.join(a.out, "log.txt"), "a")
  t0, stats = time.time(), {}
  for it in range(a.iters):
    b = beta(it)
    st = dict(err_student=[], latched=0, student_ticks=0, teacher_ticks=0, flips_student=0, ends=0, fall_clip=0, fall_start=0, hard_start=0)
    with torch.inference_mode():
      for _ in range(a.ticks):
        ln = base.episode_length_buf
        on = pushed & (ln >= k_push) & (ln < k_push + dur)
        push(base, torch.where(on[:, None], f_push, torch.zeros_like(f_push)))
        win = sense(obs["student"], fresh)
        fresh[:] = False
        a_drv = driver(obs)
        a_bak = backup(obs["guide"])
        h_map = mis.h()
        x = ((h_map - a.blend) / (0.0 - a.blend)).clamp(0.0, 1.0)
        w_t = x * x * (3.0 - 2.0 * x)
        if it >= a.beta_hold or not bool(teach.all()):
          a_st, h_st, nb_st = act(net, win, bit)
        else:
          a_st, h_st, nb_st = None, None, bit
        nb = torch.where(teach, bit | (h_map >= 0), nb_st)
        flip = nb & ~bit
        k_latch = torch.where(flip, ln, k_latch)
        bit = nb
        label = torch.where(bit.unsqueeze(-1), a_bak, (1.0 - w_t).unsqueeze(-1) * a_drv + w_t.unsqueeze(-1) * a_bak)
        idx = (torch.arange(n, device=dev) + head) % C
        BX[idx] = win.half()
        BB[idx] = bit
        BA[idx] = label
        BH[idx] = h_map.clamp(-H_CLIP, H_CLIP)
        head = (head + n) % C
        filled = min(filled + n, C)
        motors = label if a_st is None else torch.where(teach.unsqueeze(-1), label, a_st)
        if a_st is not None and bool((~teach).any()):
          st["err_student"].append(((a_st - label) ** 2).mean(-1)[~teach])
          st["flips_student"] += int((flip & ~teach).sum())
        st["student_ticks"] += int((~teach).sum())
        st["teacher_ticks"] += int(teach.sum())
        st["latched"] += int(bit.sum())
        st["fall_clip"] += int(fall_clip[command.clip_index].sum())
        st["fall_start"] += int((start_kind == 1).sum())
        st["hard_start"] += int((start_kind == 2).sum())
        done_latch = bit & (k_latch >= 0) & (ln - k_latch >= after)
        base.episode_length_buf[done_latch] = base.max_episode_length - 1
        obs, _, dones, _ = env.step(motors)
        ended = dones.nonzero().squeeze(-1)
        st["ends"] += len(ended)
        new_episodes(ended, b)
      if it == 0:                                  # set the input scaling from the first, teacher-driven ticks
        X = BX[:filled].float().flatten(0, 1)
        net.mu.copy_(X.mean(0))
        net.sd.copy_(X.std(0) + sense.width + 1e-3)
    net.train()
    la = lh = 0.0
    for _ in range(a.grad_steps):
      i = torch.randint(filled, (a.batch,), device=dev)
      pa, ph = net(BX[i].float(), BB[i])
      loss_a = ((pa - BA[i]) ** 2).mean()
      loss_h = ((H_SCALE * (ph - BH[i])) ** 2).mean()
      loss = loss_a + loss_h
      opt.zero_grad()
      loss.backward()
      opt.step()
      la += float(loss_a.detach()) / a.grad_steps
      lh += float(loss_h.detach()) / a.grad_steps
    sched.step()
    net.eval()
    if it % 20 == 0 or it == a.iters - 1:
      es = torch.cat(st["err_student"]).mean().item() if st["err_student"] else float("nan")
      tt = st["teacher_ticks"] + st["student_ticks"]
      line = (f"it {it:5d}  beta {b:.2f}  buffer {filled}  action mse {la:.4f}  h rmse {math.sqrt(lh) / H_SCALE:.4f}  "
              f"student-driven {100 * st['student_ticks'] / tt:5.1f}% (its action mse vs label {es:.4f})  latched ticks "
              f"{100 * st['latched'] / tt:5.1f}%  ticks on fall clips {100 * st['fall_clip'] / tt:4.1f}% (from fall starts {100 * st['fall_start'] / tt:4.1f}%, "
              f"other hard starts {100 * st['hard_start'] / tt:4.1f}%)  episodes ended {st['ends']}  lr {sched.get_last_lr()[0]:.2e}  "
              f"{(it + 1) * a.ticks * n / (time.time() - t0):,.0f} robot-steps/s")
      print(line, flush=True)
      log.write(line + "\n")
      log.flush()
    if (it + 1) % a.save_every == 0 or it == a.iters - 1:
      torch.save(dict(state=net.state_dict(), n_obs=n_obs, k=K, n_act=23, hidden=list(HIDDEN), terms=sense.names,
                      dims=sense.dims, noise=NOISE, encoder=ENCODER, blend=a.blend, it=it + 1, args=vars(a)),
                 os.path.join(a.out, f"student_{it + 1}.pt"))
  env.close()
  print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
  main()
