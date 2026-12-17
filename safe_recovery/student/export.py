"""Exports the student as an inference bundle, checks it against the simulator and times it on the CPU.

    python -m safe_recovery.student.export <bundle folder> --student <student_2000.pt> --map <map.pt> \
        --motion <joined.npz> --latch-h 0.0 --latch-ticks 1

Writes into the bundle folder:
  student.pt    the network alone (TorchScript): (window (b, K, 127) of raw readings, oldest first; latch bit (b,)) to
                (action (b, 23), h (b,))
  step.pt       one tick with the latch rule (TorchScript): (window, bit, run, latch h, latch ticks) to
                (action, h, bit, run), where run counts the ticks in a row with h at or above the latch line
  runtime.json  the run-time settings latch_h, latch_ticks and threads. Edit these freely; no new export is needed
  bundle.json   the joint order, the inputs term by term, the action scale and offset, the actuators, the source
                checkpoint's SHA-256 and the results of the checks
  samples.npz   readings and outputs of --keep simulated robots, for the checks here and in export_onnx.py
The bundle is run by student/runtime.py, or turned into ONNX by student/export_onnx.py.

Checks:
  1. in the simulator, step.pt against the evaluation scripts' controller (policy.Student), on the same noisy windows,
     for every robot and step
  2. on the CPU, runtime.Controller fed with the recorded readings alone, against the simulator's action, h and bit
  3. the time per tick on one CPU thread

--map and --motion only build the simulation environment. The student does not read the map.
"""
import argparse
import hashlib
import json
import os
import platform
import time


def sha(path):
  """The SHA-256 of a file."""
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def describe_actuators(ent):
  """The gains, limits and joints of every actuator group of the robot, ready for JSON."""
  out = []
  for act in ent._actuators:
    c = act.cfg
    d = {}
    for k in ("target_names_expr", "stiffness", "damping", "effort_limit", "saturation_effort", "velocity_limit", "armature", "frictionloss"):
      if hasattr(c, k):
        v = getattr(c, k)
        d[k] = list(v) if isinstance(v, tuple) else v
    d["class"] = type(act).__name__
    d["joints"] = list(act._target_names)
    out.append(d)
  return out


def step_module(net):
  """One tick as a TorchScript module: the network plus the latch rule (policy.act_latch)."""
  import torch

  class Step(torch.nn.Module):
    def __init__(self, net):
      super().__init__()
      self.net = net

    def forward(self, win, bit, run, thr: float, ticks: int):
      a, h = self.net(win, bit)
      run = torch.where(h >= thr, run + 1, torch.zeros_like(run))
      nb = bit | (run >= ticks)
      flip = nb & ~bit
      if bool(flip.any()):
        a1, _ = self.net(win, nb)
        a = torch.where(flip.unsqueeze(-1), a1, a)
      return a, h, nb, run

  return torch.jit.script(Step(net).eval())


def describe_group(base, group):
  """The terms of an observation group with their sizes, columns, functions and parameters, ready for JSON."""
  om = base.observation_manager
  cfgs = getattr(om, "_group_obs_term_cfgs", None)
  cfgs = cfgs[group] if cfgs is not None else [None] * len(om.active_terms[group])
  terms, at = [], 0
  for name, cfg, dim in zip(om.active_terms[group], cfgs, om.group_obs_term_dim[group]):
    size = int(dim[0])
    d = dict(name=name, size=size, columns=[at, at + size])
    at += size
    if cfg is not None:
      params = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in (cfg.params or {}).items()}
      d.update(function=getattr(cfg.func, "__name__", str(cfg.func)), params=params,
               scale=None if cfg.scale is None else str(cfg.scale), clip=None if cfg.clip is None else list(cfg.clip),
               delay=int(getattr(cfg, "delay_max_lag", 0)))
    terms.append(d)
  return dict(group=group, size=at, terms=terms)


def main():
  os.environ["WANDB_MODE"] = "disabled"
  os.environ.setdefault("MUJOCO_GL", "egl")
  ap = argparse.ArgumentParser()
  ap.add_argument("folder", help="the bundle folder to write")
  ap.add_argument("--student", required=True, help="a checkpoint of student/train.py")
  ap.add_argument("--motion", required=True, help="the joined clips (robot/motions.py)")
  ap.add_argument("--latch-h", type=float, required=True, help="the latch bit flips once h >= this; trained and released with 0.0")
  ap.add_argument("--latch-ticks", type=int, required=True, help="on this many ticks in a row; trained and released with 1")
  ap.add_argument("--map", required=True,
                  help="the safety map; only used to build the simulation environment")
  ap.add_argument("--robots", type=int, default=256)
  ap.add_argument("--steps", type=int, default=400)
  ap.add_argument("--keep", type=int, default=16, help="robots saved to samples.npz")
  ap.add_argument("--ticks", type=int, default=5000, help="ticks to time on the CPU; the first 200 are warm-up and do not count")
  a = ap.parse_args()
  assert a.latch_ticks >= 1

  import numpy as np
  import torch
  from safe_recovery.robot import g1_ball
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg
  from safe_recovery.student.policy import ENCODER, H_CLIP, NOISE, Student, add_student_obs, load
  from safe_recovery.tracker.switch import add_guide_obs
  from safe_recovery.tracker.train import filter_env_cfg

  g1_ball.register()
  F = os.path.abspath(a.folder)
  os.makedirs(F, exist_ok=True)
  net, ck = load(a.student, "cpu")
  netj = torch.jit.script(net)
  netj.save(os.path.join(F, "student.pt"))
  st = step_module(net)
  st.save(os.path.join(F, "step.pt"))
  json.dump(dict(latch_h=a.latch_h, latch_ticks=a.latch_ticks, threads=1), open(os.path.join(F, "runtime.json"), "w"), indent=1)

  # the simulator: the environment of evaluation/pushes.py, robots at random moments of the clips, falls among them
  J = os.path.abspath(a.motion)
  cfg, _ = filter_env_cfg(J, os.path.abspath(a.map), play=True)
  add_guide_obs(cfg)
  add_student_obs(cfg)
  cfg.commands["motion"].hold_at_end = True
  cfg.commands["motion"].sampling_mode = "uniform"
  for name in ("push_robot", "base_com", "encoder_bias", "foot_friction"):
    cfg.events.pop(name, None)
  for name in list(cfg.terminations.keys()):
    if name != "time_out":
      cfg.terminations.pop(name)
  cfg.scene.num_envs = a.robots
  cfg.seed = 11
  cfg.episode_length_s = a.steps * 0.02 + 10.0
  agent = load_rl_cfg(g1_ball.TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
  base = env.unwrapped
  spec = f"{os.path.abspath(a.student)}@{a.latch_h}:{a.latch_ticks}"
  pol = Student(base, spec)                    # the evaluation scripts' controller, with its sensor noise
  assert (pol.thr, pol.ticks) == (a.latch_h, a.latch_ticks)
  ent = base.scene["robot"]
  term = base.action_manager._terms["joint_pos"]
  stu = describe_group(base, "student")
  assert stu["size"] == ck["n_obs"] and [t["name"] for t in stu["terms"]] == list(ck["terms"])
  noise = dict(ck.get("noise", NOISE))
  meta = dict(
      name="instinctive safe recovery filter: one sensor-only network",
      sources=dict(student=dict(file=os.path.basename(a.student), sha256=sha(a.student), checkpoint_iteration=int(ck.get("it", -1)))),
      network="student.pt", step="step.pt", settings="runtime.json",
      joint_order=list(ent.joint_names), control_period_s=float(base.step_dt),
      window=dict(ticks=int(ck["k"]), order="oldest first; on the first tick (and after a restart) the window is that reading repeated"),
      latch=dict(latch_h=a.latch_h, latch_ticks=a.latch_ticks,
                 rule="run counts the ticks in a row with h >= latch_h; the bit flips once run >= latch_ticks and stays on until "
                      "the operator resets; on the flip tick the action is taken again with the bit on",
                 trained_with=dict(latch_h=0.0, latch_ticks=1), h_label="the safety map's h, clipped to +-%g" % H_CLIP),
      inputs=dict(stu, note="read straight from the robot's sensors and the operator's command, with no added noise: the network was "
                            "trained on readings with this much uniform noise per tick (%s) plus a fixed offset per joint angle of up to "
                            "%g rad; 'actions' is the action this runtime returned on the last tick" % (noise, ENCODER)),
      action=dict(scale=term._scale[0].tolist(), offset=term._offset[0].tolist(), clip=agent.clip_actions,
                  targets="offset + scale * action, joint position targets, rad"),
      actuators=describe_actuators(ent))
  json.dump(meta, open(os.path.join(F, "bundle.json"), "w"), indent=1)

  # check 1: step.pt against the controller, on the window it saw, every robot, every step
  dev = base.device
  stepg = torch.jit.load(os.path.join(F, "step.pt"), map_location=dev).eval()
  bit = torch.zeros(a.robots, dtype=torch.bool, device=dev)
  run = torch.zeros(a.robots, dtype=torch.int32, device=dev)
  worst_a = worst_h = 0.0
  bit_disagree = 0
  keep = min(a.keep, a.robots)
  rec = {k: [] for k in ("reading", "action", "h", "bit")}
  with torch.inference_mode():
    obs = env.get_observations()
    for _ in range(a.steps):
      act = pol(obs)
      win = pol.sense.buf
      ab, hb, bit, run = stepg(win, bit, run, a.latch_h, a.latch_ticks)
      worst_a = max(worst_a, float((ab - act).abs().max()))
      worst_h = max(worst_h, float((hb - pol.h).abs().max()))
      bit_disagree += int((bit != pol.latched).sum())
      for key, v in (("reading", win[:, -1]), ("action", act), ("h", pol.h), ("bit", pol.latched)):
        rec[key].append(v[:keep].detach().cpu().numpy().copy())
      obs, _, _, _ = env.step(act)
  n_held = int(pol.latched.sum())
  held_keep = int(pol.latched[:keep].sum())
  env.close()
  rec = {k: np.stack(v, 1) for k, v in rec.items()}                         # (robots, steps, ...)
  np.savez_compressed(os.path.join(F, "samples.npz"), **rec)

  # check 2: the CPU runtime from the readings alone, robot by robot from the start
  torch.set_num_threads(1)
  from safe_recovery.student.runtime import Controller
  cpu_a = cpu_h = 0.0
  cpu_bit = 0
  for i in range(keep):
    rt = Controller(F, threads=1)
    for s in range(a.steps):
      out = rt.tick(rec["reading"][i, s])
      cpu_a = max(cpu_a, float(np.abs(out["action"] - rec["action"][i, s]).max()))
      cpu_h = max(cpu_h, abs(out["h"] - float(rec["h"][i, s])))
      cpu_bit += int(out["held"] != bool(rec["bit"][i, s]))

  # check 3: the time per tick on the CPU, one thread, the samples in memory
  rt = Controller(F, threads=1)
  tall = []
  for t in range(a.ticks):
    i, s = t % keep, (t // keep) % a.steps
    t0 = time.perf_counter()
    rt.tick(rec["reading"][i, s])
    tall.append(1000 * (time.perf_counter() - t0))
  tall = np.array(tall[200:])
  meta["checks"] = dict(
      simulator=dict(robots=a.robots, steps=a.steps, held_at_end=n_held, max_action_diff=worst_a, max_h_diff=worst_h,
                     bit_disagreements=bit_disagree),
      cpu_runtime=dict(robots=keep, steps=a.steps, held_at_end=held_keep, max_action_diff=cpu_a, max_h_diff=cpu_h, bit_disagreements=cpu_bit),
      timing=dict(machine=platform.processor() or platform.machine(), threads=1, ticks=a.ticks,
                  median_ms=float(np.median(tall)), p99_ms=float(np.percentile(tall, 99)), max_ms=float(tall.max())))
  json.dump(meta, open(os.path.join(F, "bundle.json"), "w"), indent=1)
  print(json.dumps(meta["checks"], indent=1))
  print(f"bundle written to {F}")


if __name__ == "__main__":
  main()
