"""Motion clips for training: joins many clips into one file, and the mjlab command that follows them.

  concat                 joins the clips' motion files end to end. For every frame the joined file also records the clip
                         it belongs to and the frame where that clip ends (frame_clip, frame_end), plus clip_names and
                         clip_start.
  MultiMotionCommand     mjlab's tracking command (MotionCommand) on a joined file. A robot that reaches the end of its
                         own clip restarts at another moment instead of running on into the next clip. mjlab's adaptive
                         sampling covers the whole joined timeline: one bin per second, more starts where robots fail.
  MultiMotionCommandCfg  its config, mjlab's MotionCommandCfg with these options (all off by default):
    off_floor_starts     robots start only on moments where no forbidden part of the clip's pose is on the floor (one of
                         the two floor gaps of safety_map/floor_gap.py is above 0). A start drawn on a floor moment is
                         moved to one drawn evenly from the allowed moments.
    low_or_bent_starts   with off_floor_starts: only moments with the pelvis below 0.6 m or the torso leaning more than
                         30 degrees from vertical, drawn evenly. Squats and bends are rare in the clips; this option
                         collects enough states near them (safety_map/label.py).
    hold_at_end          a robot whose clip ends keeps the clip's last frame as its command. Without it mjlab moves the
                         robot to a new moment and writes that moment's pose into it.

Join the clips (only numpy is needed):
    python -m safe_recovery.robot.motions joined.npz clip1.npz [clip2.npz ...]
"""
import sys
from dataclasses import dataclass

import numpy as np

KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def concat(files, out):
  """Joins the .npz motion files `files` (as written by convert_motion.py, all at one frame rate) into `out`."""
  parts = [np.load(f) for f in files]
  fps = float(parts[0]["fps"][0])
  assert all(float(p["fps"][0]) == fps for p in parts), "the clips have different frame rates"
  lengths = np.array([len(p["joint_pos"]) for p in parts])
  ends = np.cumsum(lengths)
  data = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
  names = np.array([f.split("/")[-1].removesuffix(".npz") for f in files])
  np.savez(out, fps=np.array([fps]), frame_end=np.repeat(ends, lengths).astype(np.int64), frame_clip=np.repeat(np.arange(len(parts)), lengths).astype(np.int32),
           clip_names=names, clip_start=(ends - lengths).astype(np.int64), **data)
  print(f"{len(parts)} clips, {int(ends[-1])} frames ({ends[-1] / fps / 60:.1f} min) joined into {out}")


try:
  import torch
  from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

  class MultiMotionCommand(MotionCommand):
    """mjlab's MotionCommand on a joined file; each robot stays within its own clip."""

    def __init__(self, cfg, env):
      super().__init__(cfg, env)
      d = np.load(cfg.motion_file)
      self.frame_end = torch.tensor(d["frame_end"], dtype=torch.long, device=self.device)
      self.frame_clip = torch.tensor(d["frame_clip"], dtype=torch.long, device=self.device)
      self.start_ok, self.starts = None, None
      if cfg.off_floor_starts:
        from safe_recovery.safety_map.floor_gap import FloorGap
        names = list(self.robot.body_names)
        pos, quat = torch.as_tensor(d["body_pos_w"]), torch.as_tensor(d["body_quat_w"])
        assert pos.shape[1] == len(names), f"the motion has {pos.shape[1]} bodies, the robot {len(names)}"
        fg = FloorGap(names)
        gap = torch.cat([fg(pos[i:i + 20000], quat[i:i + 20000]) for i in range(0, len(pos), 20000)])
        self.start_ok = (gap.max(-1).values > 0).to(self.device)
        if cfg.low_or_bent_starts:
          ti = [n.split("/")[-1] for n in names].index("torso_link")
          q = quat[:, ti]
          lean = torch.rad2deg(torch.arccos((1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0)))
          self.start_ok &= ((pos[:, 0, 2] < 0.6) | (lean > 30.0)).to(self.device)
        self.starts = torch.where(self.start_ok)[0]
        print(f"off-floor starts: {len(self.starts)} of {len(pos)} clip moments ({100 * len(self.starts) / len(pos):.1f}%)", flush=True)

    def _off_floor(self, env_ids):
      """Moves starts that are not allowed to moments drawn evenly from the allowed ones."""
      if self.starts is not None and len(env_ids) > 0:
        bad = ~self.start_ok[self.time_steps[env_ids]]
        if bool(bad.any()):
          ids = env_ids[bad]
          self.time_steps[ids] = self.starts[torch.randint(len(self.starts), (len(ids),), device=self.device)]

    def _adaptive_sampling(self, env_ids):
      super()._adaptive_sampling(env_ids)
      self._off_floor(env_ids)

    def _uniform_sampling(self, env_ids):
      super()._uniform_sampling(env_ids)
      self._off_floor(env_ids)

    @property
    def clip_index(self):
      """(n,): the index of the clip each robot is following."""
      return self.frame_clip[self.time_steps]

    def _update_command(self):
      at_end = (self.time_steps + 1) >= self.frame_end[self.time_steps]
      if self.cfg.hold_at_end:
        # mjlab's update adds one frame, so step back one first: the command stays on the last frame and nothing is
        # written into the robot's state
        self.time_steps[at_end] -= 1
      else:
        # send these to the last frame of the joined file: mjlab's update then steps past the end and restarts them at
        # a new moment, with that moment's pose written into the robot
        self.time_steps[at_end] = self.motion.time_step_total - 1
      super()._update_command()

  @dataclass(kw_only=True)
  class MultiMotionCommandCfg(MotionCommandCfg):
    off_floor_starts: bool = False
    hold_at_end: bool = False         # no jump to a new moment when a clip ends
    low_or_bent_starts: bool = False  # with off_floor_starts: only moments with a low pelvis or a bent torso

    def build(self, env):
      return MultiMotionCommand(self, env)

except ImportError:          # concat needs only numpy
  pass


if __name__ == "__main__":
  concat(sys.argv[2:], sys.argv[1])
