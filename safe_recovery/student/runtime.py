"""Reference run-time of the student: runs the bundle written by student/export.py on the CPU, one call per 20 ms tick.

    from safe_recovery.student.runtime import Controller
    ctrl = Controller("<bundle folder>")
    out = ctrl.tick(reading)      # every 20 ms
    ctrl.reset()                  # the operator's reset

Input. `reading` is 127 numbers in SI units, raw (add no noise). bundle.json "inputs" lists the terms and their columns;
joints follow its "joint_order".
    0-45     the command: 23 reference joint angles, then 23 reference joint speeds
    46-51    the reference torso orientation in the robot's torso frame: the first two columns of the rotation matrix,
             row by row (r00, r01, r10, r11, r20, r21)
    52-54    the pelvis gyro
    55-77    the joint angles minus the default pose (the pose is bundle.json "action" "offset")
    78-100   the joint speeds
    101-123  the "action" this class returned on the last tick, zeros on the first
    124-126  the gravity direction in the pelvis frame, unit length, (0, 0, -1) when upright
The class keeps the window of the last 5 ticks itself. The first tick fills the window with its reading.

Latch. A counter holds the number of ticks in a row with h >= latch_h. When it reaches latch_ticks, the latch bit turns
on, the action is taken again with the bit on, and the bit stays on until reset(). While it is off the network follows
the command and blends toward the backup policy as h nears 0. While it is on the network acts as the backup
policy: it catches the robot in the three-point stance and holds it there. Both settings come from runtime.json (0.0 and 1 as
trained and released) or from the arguments.

Reset. reset() only clears the bit and the counter; the window keeps running. If h is still at or above latch_h, the bit
turns on again. After a gap in the readings, make a new Controller.

Output of tick(), a dict:
    targets  23 joint position targets in rad for the motors' PD loop: offset + scale * action
    action   the raw network output, to feed back in the next reading
    h        the student's own safety value: below 0 safe, 0 the boundary, above 0 unsafe
    held     True once the latch bit is on
    ms       the time the tick took
"""
import json
import os
import time

import numpy as np
import torch


class Controller:
  """The student with its window and latch, for one robot. The arguments override runtime.json."""

  def __init__(self, folder, latch_h=None, latch_ticks=None, threads=None):
    cfg = json.load(open(os.path.join(folder, "runtime.json")))
    self.meta = json.load(open(os.path.join(folder, "bundle.json")))
    torch.set_num_threads(int(threads or cfg.get("threads", 1)))
    self.step = torch.jit.load(os.path.join(folder, self.meta["step"]), map_location="cpu").eval()
    self.latch_h = float(cfg["latch_h"] if latch_h is None else latch_h)
    self.latch_ticks = int(cfg["latch_ticks"] if latch_ticks is None else latch_ticks)
    assert self.latch_ticks >= 1
    self.k = int(self.meta["window"]["ticks"])
    self.n = int(self.meta["inputs"]["size"])
    self.scale = np.array(self.meta["action"]["scale"], np.float32)
    self.offset = np.array(self.meta["action"]["offset"], np.float32)
    self.bit = torch.zeros(1, dtype=torch.bool)
    self.run = torch.zeros(1, dtype=torch.int32)
    self.win = None

  def reset(self):
    """The operator's reset: clears the latch bit and the counter. The window keeps running."""
    self.bit = torch.zeros(1, dtype=torch.bool)
    self.run = torch.zeros(1, dtype=torch.int32)

  @torch.no_grad()
  def tick(self, reading):
    """One 20 ms tick. reading: the 127 inputs. Returns dict(action, targets, h, held, ms)."""
    t0 = time.perf_counter()
    x = torch.from_numpy(np.asarray(reading, np.float32).reshape(1, 1, self.n))
    self.win = x.expand(1, self.k, self.n).clone() if self.win is None else torch.cat([self.win[:, 1:], x], 1)
    a, h, self.bit, self.run = self.step(self.win, self.bit, self.run, self.latch_h, self.latch_ticks)
    a = a[0].numpy()
    return dict(action=a, targets=self.offset + self.scale * a, h=float(h[0]), held=bool(self.bit[0]),
                ms=1000 * (time.perf_counter() - t0))
