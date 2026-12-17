"""Score a plan: how far it breaks each rule of a safe recovery. A penalty of 0 means that every rule holds.

    python planner/python/score.py <plan.csv> [<plan.csv> ...]          prints a table
    python planner/python/score.py --csv <out.csv> <plan.csv> ...       writes the same numbers to a file

The plans are the files that recovery_planner dumps. The penalty (column fine) is the positive part of every rule summed
over the plan, plus alpha_f times the positive part of the rules at the end, as in a predictive control barrier
function. The rules (limits in RULES; the solver aims a little inside each, see planner/env.sh):
  joints   every joint inside its range
  speed    every joint speed within its motor's top speed
  torque   every motor inside its torque-speed line: torque / peak + speed / top speed <= 1 while the motor drives the
           motion, and torque / peak <= 1 while it brakes. The torque is the full one: it holds the pose against gravity
           and the floor and speeds up the limbs and the motor's own rotor. The simulator's motors have no such line.
  floor    no contact point sinks deeper than 3.5 cm into the spring floor
  travel   no contact slides farther than 5 cm while it carries weight, since the planner's friction is soft
  clear    on the collision shapes: every shape but the feet and the right hand stays above the floor, the arms stay
           clear of the legs, and the left leg stays clear of the right leg
  wrist    the torque that the locked wrist joints would need; only reported unless PLANNER_RULE_WRIST is set
  dv       each joint's acceleration within a cap, with PLANNER_DV_CAPS only
  stance   at the end: both soles and the hand on the floor, each pressing with at least 15 N, and the body at rest

Two more columns say how close a plan comes to a limit; both are <= 0 when every rule they cover holds:
  room     the largest value minus limit of any rule, each in its own unit
  margin   the largest value / limit - 1 of the motor rules and the floor rule along the plan; margin_rule names the
           rule that sets it. The other rules are left out because the solver rests at its own aim inside their limits
           in nearly every plan, so they say nothing about the state.
valid says whether the plan stayed inside its root frame (frames.py). The peaks, hops and flight time are reported and
not scored. Whether the plan obeys the dynamics is checked by the planner's exact replay, replay_far in its RESULT line.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from robot import G, WRISTS, Robot, zyx_to_rotation

RULES = dict(
  speed=1.0,        # joint speeds within this fraction of the motors' top speed
  torque=1.0,       # motor torque within this fraction of peak
  sink=0.035,       # m
  travel=0.05,      # m
  stance_z=0.004,   # m: at the end each sole's centre and the hand are no higher than this above the floor
  press=15.0,       # N: and each carries at least this much
  momentum=0.02,    # at the end: each momentum number (per unit mass) within this
  rest=0.1,         # at the end: each momentum number's rate within this (m/s^2); priced in units of g
  alpha_f=100.0,    # price of the end rules
  chart_pitch=1.3,  # rad: a plan whose root frame pitches past this is not valid (the solver's guard is 1.2)
  wrist=float(os.environ.get("PLANNER_RULE_WRIST", "0")),   # the locked wrists' torque within this fraction of their motors' peak (0: only reported)
  dc=float(os.environ.get("PLANNER_RULE_DC", "1")),         # 1: the torque rule is the motor's torque-speed line; 0: torque alone
  # Two limbs that overlap by start_overlap or less at the first moment are not penalized for it until start_grace: a
  # start pose can already have a wrist a millimetre inside a hip's shape, and that is not the plan's doing.
  start_overlap=0.003,  # m
  start_grace=0.05,     # s
  # PLANNER_RULE_TORQUE: "full" is the whole motor torque, "hold" only the part that holds the pose against gravity and
  # the floor. PLANNER_DV_CAPS names a table of caps on each joint's acceleration (a row per joint, the cap in the
  # column PLANNER_DV_COLUMN); dv scales them, and PLANNER_DV_FREE_FIRST=1 leaves the first step free.
  torque_kind=os.environ.get("PLANNER_RULE_TORQUE", "full"),
  dv=1.0,
  dv_caps=os.environ.get("PLANNER_DV_CAPS", ""),
  dv_column=os.environ.get("PLANNER_DV_COLUMN", "cap_rad_s2"),
  dv_free_first=os.environ.get("PLANNER_DV_FREE_FIRST", "1") == "1",
  # 1: no torque rule at the first moment, which belongs to the start state (as the planner's G1_TORQUE_FREE_FIRST).
  torque_free_first=os.environ.get("PLANNER_TORQUE_FREE_FIRST", "0") == "1",
)
_CAPS = {}


def dv_caps(robot, R=RULES):
  """Each joint's cap on its acceleration (rad/s^2), in the robot's joint order, or None without PLANNER_DV_CAPS."""
  if not R["dv_caps"]:
    return None
  key = (R["dv_caps"], R["dv_column"], tuple(robot.joints))
  if key not in _CAPS:
    t = pd.read_csv(R["dv_caps"]).set_index("joint")
    _CAPS[key] = np.array([float(t.loc[j, R["dv_column"]]) for j in robot.joints])
  return _CAPS[key]


class Wrists:
  """The torque that the six locked wrist joints would have to give: the inverse dynamics of the robot with all 29
  joints, with the wrists at zero, where the planner locks them."""

  def __init__(self, robot):
    self.full = Robot(lock_wrists=False)
    self.idx = np.array([self.full.joints.index(j) for j in robot.joints])   # where the planner's 23 joints sit among the 29
    self.w = np.array([self.full.joints.index(j) for j in WRISTS])
    self.limit = self.full.torque_max[self.w]
    self.names = [j.replace("_joint", "") for j in WRISTS]

  def torque(self, x35, vj, aj, wrenches):
    x, v, a = np.zeros(12 + 29), np.zeros(29), np.zeros(29)
    x[:12], x[12 + self.idx] = x35[:12], x35[12:]
    v[self.idx], a[self.idx] = vj, aj
    return self.full.motor_torque(x, v, a, wrenches)[0][self.w]


_ROBOTS = {}


def robot_for(nj):
  """The robot a plan with nj joints was made for: 23 (wrists locked at zero) or 29 (wrists free)."""
  if nj not in _ROBOTS:
    _ROBOTS[nj] = Robot(lock_wrists=(nj == 23))
  return _ROBOTS[nj]


def plan_joints(d):
  """How many joints a plan file has: its x columns minus the twelve of momentum and pelvis."""
  return sum(1 for c in d.columns if re.fullmatch(r"x\d+", c)) - 12


def score(path, robot=None, R=RULES, wrists=None):
  """Score one plan file. Returns a dict with the penalty (fine), its parts, the margins and the peaks."""
  d = pd.read_csv(path)
  t = d["t"].to_numpy()
  nj = plan_joints(d)
  if robot is None or robot.nj != nj:
    robot = robot_for(nj)
    wrists = None
  X = d[[f"x{i}" for i in range(12 + nj)]].to_numpy()
  W = d[[f"u{i}" for i in range(18)]].to_numpy().reshape(len(d), 3, 6)       # the floor's wrenches on the left sole, right sole and hand
  V_END = d[[f"u{i}" for i in range(18, 18 + nj)]].to_numpy()                 # the joint speeds each step ends with
  A = d[[f"a{i}" for i in range(nj)]].to_numpy()                              # the joint accelerations (rad/s^2): the planner's inputs
  free_wrists = nj == 29                                                      # the wrists are joints of the plan: their torque is read off the plan itself
  wj = np.array([robot.joints.index(j) for j in WRISTS]) if free_wrists else np.array([], int)
  body = np.array([j for j in range(nj) if j not in set(wj.tolist())])
  C = d[["c0", "c1", "c2"]].to_numpy().astype(bool)
  floor_z = float(d["floor"].iloc[0])
  tilt = np.radians(float(d["tilt"].iloc[0])) if "tilt" in d.columns else 0.0
  mg = robot.mass * G
  parts = dict(joints=0.0, speed=0.0, torque=0.0, wrist=0.0, floor=0.0, travel=0.0, clear=0.0, dv=0.0)
  caps = dv_caps(robot, R)
  hold = R["torque_kind"] == "hold"
  peak = dict(torque=0.0, torque_joint="", torque_static=0.0, speed=0.0, speed_joint="", accel=0.0, base_res=0.0, sink=0.0, clear=np.inf, dv=0.0, dv_joint="",
              hand_n=0.0, force_bw=0.0, pelvis_tilt=0.0, chart_pitch=0.0, wrist=0.0, wrist_joint="", start_overlap=0.0, dc=0.0, dc_joint="")
  dc_over = 0.0                                                                # reported only: how far the plan is outside the torque-speed line, summed
  if wrists is None and not free_wrists:
    wrists = Wrists(robot)                                                     # for the report, also when the wrist rule is off
  n_floor = len(robot.clear_names) - len(robot.pairs)                          # the clear rule's rows: the floor rows first, then the limb pairs
  excused = None                                                               # limb pairs excused for their start overlap
  worst = -np.inf
  clear_row, clear_t = "", np.nan                                              # the tightest row of the bodies-clear rule, and when

  edge = {}                                                                    # the margin's parts: each rule's largest share of its limit

  def add(name, values, limit=None):
    nonlocal worst
    values = np.atleast_1d(np.asarray(values, float))
    parts[name] += np.maximum(0, values).sum()
    worst = max(worst, values.max())
    if limit is not None:
      edge[name] = max(edge.get(name, -np.inf), float(values.max()) / limit)

  for k in range(len(X)):
    x = X[k]
    places, _ = robot.place(x)
    add("joints", np.concatenate([x[12:] - robot.q_hi, robot.q_lo - x[12:]]))
    deep = floor_z - np.concatenate(robot.point_bottoms())                     # every spring point: the soles' corners and the hand's ball
    add("floor", deep - R["sink"], R["sink"])
    gap = robot.clearances(floor_z)
    if k == 0:
      pairs = gap[n_floor:]
      excused = np.concatenate([np.zeros(n_floor, bool), (pairs < 0) & (pairs >= -R["start_overlap"])])
      peak["start_overlap"] = float(max(0.0, -pairs.min()))
    if excused.any() and t[k] - t[0] < R["start_grace"] - 1e-9:
      gap = np.where(excused, np.maximum(gap, 0.0), gap)
    add("clear", -gap)
    peak["sink"] = max(peak["sink"], float(deep.max()))
    if gap.min() < peak["clear"]:
      peak["clear"], clear_row, clear_t = float(gap.min()), robot.clear_names[int(gap.argmin())], float(t[k])
    Rp = zyx_to_rotation(*x[9:12])
    peak["pelvis_tilt"] = max(peak["pelvis_tilt"], float(np.arccos(np.clip(Rp[2, 2], -1, 1))))
    Rroot = Rp @ zyx_to_rotation(0.0, -tilt, 0.0)                              # the solver's root frame
    peak["chart_pitch"] = max(peak["chart_pitch"], abs(float(np.arcsin(np.clip(-Rroot[2, 0], -1, 1)))))
    if k < len(X) - 1 and t[k + 1] > t[k]:                                     # this row's input acts over a real step
      dt = t[k + 1] - t[k]
      vj = V_END[k] - dt * A[k]                                                # the speeds this moment has (the planner's state)
      ratio_end = np.abs(V_END[k]) / robot.speed_max
      add("speed", ratio_end / R["speed"] - 1.0, 1.0)
      if hold:
        tau, base = robot.holding_torque(x, W[k]), np.zeros(6)
      else:
        tau, base = robot.motor_torque(x, vj, A[k], W[k])
      if caps is not None:                                                     # each joint's acceleration within its cap
        dv_ratio = np.abs(A[k]) / caps
        if k > 0 or not R["dv_free_first"]:
          add("dv", dv_ratio[body] - R["dv"], R["dv"])
          jv = int(body[int(dv_ratio[body].argmax())])
          if dv_ratio[jv] > peak["dv"]:
            peak["dv"], peak["dv_joint"] = float(dv_ratio[jv]), robot.joints[jv]
      ratio_all = np.abs(tau) / robot.torque_max
      ratio = ratio_all[body]
      # The torque-speed line: while the motor drives the motion (torque and speed of one sign) it gives full torque at
      # rest and none at top speed; while it brakes it gives full torque. The speed is this moment's, the one the torque
      # was computed with.
      dc = ratio_all + np.maximum(0.0, np.sign(tau) * vj) / robot.speed_max
      dc_over += float(np.maximum(0.0, dc - 1.0).sum())
      line = dc if R["dc"] > 0 else ratio_all                                  # what the torque rule holds within 1.0
      if k > 0 or not R["torque_free_first"]:                                  # the first moment can be left to the start state
        add("torque", line[body] - R["torque"], R["torque"])
      if free_wrists:
        ratio_w = line[wj]
        if R["wrist"] > 0:
          add("wrist", ratio_w - R["wrist"])
        jw = int(ratio_w.argmax())
        if ratio_w[jw] > peak["wrist"]:
          peak["wrist"], peak["wrist_joint"] = float(ratio_w[jw]), robot.joints[wj[jw]].replace("_joint", "")
      elif wrists is not None:
        ratio_w = np.abs(wrists.torque(x, vj, A[k], W[k])) / wrists.limit
        if R["wrist"] > 0:
          add("wrist", ratio_w - R["wrist"])
        jw = int(ratio_w.argmax())
        if ratio_w[jw] > peak["wrist"]:
          peak["wrist"], peak["wrist_joint"] = float(ratio_w[jw]), wrists.names[jw]
      jd = int(dc.argmax())
      if dc[jd] > peak["dc"]:
        peak["dc"], peak["dc_joint"] = float(dc[jd]), robot.joints[jd]
      tau_s = robot.holding_torque(x, W[k])                                    # the holding torque alone, for the report
      j, js = int(body[int(ratio.argmax())]), int(ratio_end.argmax())           # the worst motor among the body's (the wrists have their own column)
      if ratio_all[j] > peak["torque"]:
        peak["torque"], peak["torque_joint"] = float(ratio_all[j]), robot.joints[j]
      if ratio_end[js] > peak["speed"]:
        peak["speed"], peak["speed_joint"] = float(ratio_end[js]), robot.joints[js]
      peak["torque_static"] = max(peak["torque_static"], float((np.abs(tau_s) / robot.torque_max).max()))
      peak["accel"] = max(peak["accel"], float(np.abs(A[k]).max()))
      peak["base_res"] = max(peak["base_res"], float(np.abs(base).max()))
      peak["hand_n"] = max(peak["hand_n"], float(W[k][2][2]))
      peak["force_bw"] = max(peak["force_bw"], float(W[k][:, 2].sum() / mg))
  add("travel", d[["travel0", "travel1", "travel2"]].to_numpy()[-1] - R["travel"])

  # the end: at rest, on both soles and the hand, pressing
  k_last = max(k for k in range(len(X) - 1) if t[k + 1] > t[k])
  rate = robot.momentum_rate(X[k_last], W[k_last])
  places, _ = robot.place(X[-1])
  high = [places[c][0][2] - robot.contact_points[c][1] - floor_z - R["stance_z"] for c in range(3)]   # each sole's centre; the lowest point of the hand's ball
  push = W[k_last][:, 2]
  end = np.concatenate([np.abs(X[-1, :6]) - R["momentum"], (np.abs(rate) - R["rest"]) / G, high, (R["press"] - push) / mg])
  stance = float(np.maximum(0, end).sum())
  worst = max(worst, end.max())
  fine = sum(parts.values()) + R["alpha_f"] * stance
  dts = np.diff(t)
  margin_rule = max(edge, key=edge.get) if edge else ""
  out = dict(plan=os.path.basename(path), n_joints=nj, moments=len(X) - 1, t_end=t[-1], fine=fine, room=worst, stance=stance,
             margin=edge.get(margin_rule, np.nan), margin_rule=margin_rule,
             pelvis_rise=float(X[:, 8].max() - X[0, 8]), up_speed_peak=float(X[:, 2].max()), dc_over=dc_over,
             valid=bool(peak["chart_pitch"] <= R["chart_pitch"]), tilt_deg=np.degrees(tilt),
             hop_s=float(dts[~C[:-1, 0] & ~C[:-1, 1]].sum()), flight_s=float(dts[~C[:-1].any(axis=1)].sum()),
             touchdown=float(t[np.argmax(C[:, 2])]) if C[:, 2].any() else np.nan,
             end_push_min=float(push.min()), end_height_max=float(max(high) + R["stance_z"]), clear_row=clear_row, clear_t=clear_t,
             torque_rule=R["torque_kind"], dv_rule=(R["dv_column"] if caps is not None else ""))
  out.update(parts)
  out.update({f"{k}_peak" if not k.endswith("joint") else k: v for k, v in peak.items()})
  return out


def main(argv):
  robot, wrists = None, None                # each plan is scored on the robot it was made for (23 or 29 joints)
  if argv and argv[0] == "--csv":
    rows = [score(p, robot, wrists=wrists) for p in argv[2:]]
    pd.DataFrame(rows).to_csv(argv[1], index=False)
    print(f"{len(rows)} plans scored into {argv[1]}")
    return
  print(f"{'plan':30s} {'joint':>6s} {'speed':>6s} {'torq':>6s} {'wrist':>6s} {'floor':>6s} {'trav':>6s} {'clear':>6s} {'stance':>7s} {'penalty':>8s} | "
        f"{'torque':>6s} {'wrist':>6s} {'static':>6s} {'speed':>5s} {'accel':>6s} {'tilt':>5s} {'hand N':>6s} {'hop s':>5s} {'base res':>8s}")
  for p in argv:
    s = score(p, robot, wrists=wrists)
    print(f"{s['plan']:30s} {s['joints']:6.2f} {s['speed']:6.2f} {s['torque']:6.2f} {s['wrist']:6.2f} {s['floor']:6.3f} {s['travel']:6.3f} {s['clear']:6.2f} {s['stance']:7.4f} {s['fine']:8.3f} | "
          f"{s['torque_peak']:6.2f} {s['wrist_peak']:6.2f} {s['torque_static_peak']:6.2f} {s['speed_peak']:5.2f} {s['accel_peak']:6.0f} {np.degrees(s['pelvis_tilt_peak']):5.0f} {s['hand_n_peak']:6.0f} {s['hop_s']:5.2f} {s['base_res_peak']:8.1e}"
          f"   worst motor {s['torque_joint']}, worst wrist {s['wrist_joint']}, fastest {s['speed_joint']}, tightest {s['clear_row']} {100 * s['clear_peak']:.1f} cm at {s['clear_t']:.2f} s"
          + ("" if s["valid"] else "   NOT VALID: left its root frame"))


if __name__ == "__main__":
  main(sys.argv[1:])
