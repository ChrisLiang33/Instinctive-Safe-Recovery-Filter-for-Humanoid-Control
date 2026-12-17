"""The floor gap: how high the lowest body part that may not touch the floor is above the floor, in m.

The floor gap is the safety map's 34th input and the test for a forbidden contact. It covers every shape of
robot/shapes_ball.csv marked floor = 1, which is every part but the soles and the right hand's ball. Each shape is a
capsule or a ball; its height is the lowest point of its two end balls above the floor's surface.

There are two gaps because the map is mirrored (train.py):
  gap         the right hand's ball may touch the floor, the left one may not
  gap_mirror  the left hand's ball may touch, the right one may not
The mirror swaps them. A contact is forbidden when both are <= 0: the robot may rest on either ball, but not on both
and not on any other part.

FloorGap       both gaps from body poses in torch, for every robot of an mjlab entity at once
StateGap       both gaps of planner states (the 35 numbers of features.py), by MuJoCo's kinematics
map_inputs     the input columns of a saved map, for planner states

    python -m safe_recovery.safety_map.floor_gap dataset.npz gaps.npz [check.npz ...]

As a script it writes the gaps of a set of planner states (x58, kind, episode, snapshot, clip), which train.py reads
with --floor, and prints three checks: against the set's "floor" labels, against gaps from another kinematics library
(each check.npz: pick, episode, snapshot, floor, gap, gap_mirror), and of the mirror.
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = os.path.join(HERE, "..", "robot", "shapes_ball.csv")
# The planner's floor is a spring floor. FLOOR is the height of its surface, set so that the reference standing pose
# rests on the springs (floor_auto in planner/python/start_states.py). The soles of a standing robot sink 3.87 mm in.
FLOOR = 0.005300182216625803              # m, in the planner's heights
FLOOR_SHIFT = 0.00530018 - 0.00387        # m: a height in the planner less the same height in the simulator
SURFACE = FLOOR - FLOOR_SHIFT             # m: the spring floor's surface above the simulator's hard floor (3.87 mm)


def _rot(q):
  """(..., 4) unit quaternions w, x, y, z -> (..., 3, 3) rotation matrices."""
  w, x, y, z = q.unbind(-1)
  return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


class FloorGap:
  """gap and gap_mirror from the poses of a robot's bodies (the simulator's heights, with the hard floor at 0)."""

  def __init__(self, body_names, device="cpu", shapes=SHAPES):
    rows = [r for r in csv.DictReader(open(shapes)) if r["floor"] == "1" or r["name"] == "right_hand_ball"]
    names = [n.split("/")[-1] for n in body_names]
    links = sorted({r["link"] for r in rows})
    self.names = [r["name"] for r in rows]
    self.body_idx = torch.tensor([names.index(l) for l in links], device=device)
    self.link_of = torch.tensor([links.index(r["link"]) for r in rows], device=device)
    self.ends = torch.tensor([[[float(r["ax"]), float(r["ay"]), float(r["az"])], [float(r["bx"]), float(r["by"]), float(r["bz"])]] for r in rows],
                             dtype=torch.float64, device=device)                              # (shapes, 2 ends, 3), link frame
    self.radius = torch.tensor([float(r["radius"]) for r in rows], dtype=torch.float64, device=device)
    self.rule = torch.tensor([r["floor"] == "1" for r in rows], device=device)
    self.mirror = torch.tensor([(r["floor"] == "1" and r["name"] != "left_hand_ball") or r["name"] == "right_hand_ball" for r in rows], device=device)

  def lows(self, pos, quat):
    """Each shape's lowest point above the surface (m), as (n, shapes). pos is (n, bodies, 3) and quat (n, bodies, 4),
    w x y z, both in the order of body_names."""
    p = pos[:, self.body_idx][:, self.link_of].to(self.ends.dtype)                            # (n, shapes, 3)
    Rz = _rot(quat[:, self.body_idx][:, self.link_of].to(self.ends.dtype))[..., 2, :]           # the z row of each rotation
    z = p[..., 2:3] + torch.einsum("nsk,sek->nse", Rz, self.ends)                               # the two end balls' centres
    return z.min(-1).values - self.radius - SURFACE

  def __call__(self, pos, quat):
    """(n, 2): gap and gap_mirror."""
    low = self.lows(pos, quat)
    inf = torch.tensor(float("inf"), dtype=low.dtype, device=low.device)
    return torch.stack([torch.where(self.rule, low, inf).min(-1).values, torch.where(self.mirror, low, inf).min(-1).values], -1)

  def of_entity(self, ent):
    """(n, 2) float32 for every robot of an mjlab entity (FloorGap(ent.body_names, device))."""
    pose = ent.data.body_link_pose_w
    return self(pose[..., :3], pose[..., 3:7]).float()


class StateGap:
  """gap and gap_mirror of planner states (the 35 numbers), by MuJoCo's kinematics, one state at a time."""

  def __init__(self):
    import mujoco
    from safe_recovery.robot import g1_ball
    from safe_recovery.safety_map.features import zyx
    self.mujoco, self.zyx = mujoco, zyx
    self.m = g1_ball.get_ball_spec().compile()
    self.d = mujoco.MjData(self.m)
    m = self.m
    self.fg = FloorGap([m.body(b).name for b in range(m.nbody)])
    self.hinge_q = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]

  def poses(self, x35):
    """The body poses of planner states: positions (n, bodies, 3) and quaternions (n, bodies, 4)."""
    x35 = np.atleast_2d(x35)
    m, d = self.m, self.d
    pos, quat = np.zeros((len(x35), m.nbody, 3)), np.zeros((len(x35), m.nbody, 4))
    q = np.zeros(4)
    for i, x in enumerate(x35):
      self.mujoco.mju_mat2Quat(q, self.zyx(x[9], x[10], x[11]).reshape(-1))
      d.qpos[:] = 0.0
      d.qpos[0:3] = x[6:9] - np.array([0.0, 0.0, FLOOR_SHIFT])      # the simulator's hard floor is at 0
      d.qpos[3:7] = q
      d.qpos[self.hinge_q] = x[12:35]
      self.mujoco.mj_kinematics(m, d)
      pos[i], quat[i] = d.xpos, d.xquat
    return torch.as_tensor(pos), torch.as_tensor(quat)

  def __call__(self, x35):
    return self.fg(*self.poses(x35)).numpy()

  def lows(self, x35):
    return self.fg.lows(*self.poses(x35)).numpy()


def map_inputs(model, x58, state_gap=None):
  """The columns a saved map (train.py's map.pt) reads, for planner states x58 (the 35 numbers, then the joint speeds) or
  x35: the 33 features, plus the joint speeds for a 56-column map or the two floor gaps for a 35-column map."""
  from safe_recovery.safety_map.features import features
  x58 = np.atleast_2d(x58)
  width = int(model.P.shape[0])
  if width == 56:
    return features(x58[:, :35], x58[:, 35:58])
  f = features(x58[:, :35])
  if width == 35:
    f = np.concatenate([f, (state_gap or StateGap())(x58[:, :35])], axis=1)
  return f


def main(dataset, out, *checks):
  from safe_recovery.safety_map.features import mirror_x35
  d = np.load(dataset)
  x = d["x58"][:, :35]
  sg = StateGap()
  gap = sg(x)
  np.savez_compressed(out, gap=gap[:, 0], gap_mirror=gap[:, 1], episode=d["episode"], snapshot=d["snapshot"], clip=d["clip"])
  floor = d["kind"] == "floor"
  on = gap[:, 0] <= 0
  print(f"{len(x)} states of {dataset}: on the floor by the gap {int(on.sum())}, labelled floor {int(floor.sum())}; "
        f"agree on {int((on == floor).sum())}; gap of the floor-labelled states from {gap[floor, 0].min():.4f} to {gap[floor, 0].max():.4f} m, "
        + (f"of the others from {gap[~floor, 0].min():.4f} m" if (~floor).any() else "no others"))
  for c in checks:                                                 # the same gaps from another kinematics library
    p = np.load(c)
    i = p["pick"]
    assert (p["episode"] == d["episode"][i]).all() and (p["snapshot"] == d["snapshot"][i]).all(), f"{c} was made from other states"
    print(f"  against the check file ({c}, {len(i)} states, floor {float(p['floor'])!r}): gap differs by at most {np.abs(gap[i, 0] - p['gap']).max() * 1000:.4f} mm, "
          f"gap_mirror by {np.abs(gap[i, 1] - p['gap_mirror']).max() * 1000:.4f} mm")
  rng = np.random.default_rng(0)
  k = rng.choice(len(x), size=min(500, len(x)), replace=False)
  xm, _ = mirror_x35(x[k])
  gm = sg(xm)
  print(f"  the mirror on {len(k)} states: the mirrored state's gap against this state's gap_mirror, at most {np.abs(gm[:, 0] - gap[k, 1]).max() * 1000:.4f} mm; "
        f"its gap_mirror against this state's gap, at most {np.abs(gm[:, 1] - gap[k, 0]).max() * 1000:.4f} mm")
  print(f"saved {out}")


if __name__ == "__main__":
  main(*sys.argv[1:])
