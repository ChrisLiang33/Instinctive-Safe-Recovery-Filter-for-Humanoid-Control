"""The inputs of the safety map and their left-right mirror. numpy only; train.py applies the same mirror in torch.

A planner state x35 is 35 numbers: the momentum per unit mass about the centre of mass (3 linear, 3 angular, world
axes), the pelvis's position (3), its yaw, pitch and roll (3), and the 23 joint angles in the order of JOINTS.

features(x35) gives 33 numbers in the pelvis frame. They leave out the pelvis's x, y and yaw, so they do not depend on
where the robot stands or which way it faces:
  0:3    the direction of gravity, a unit vector
  3:6    the linear momentum per unit mass, which is the velocity of the centre of mass (m/s)
  6:9    the angular momentum about the centre of mass per unit mass (m^2/s)
  9      the pelvis's height above the ground (m)
  10:33  the 23 joint angles (rad)
features(x35, speeds) appends the 23 joint speeds (56 numbers). The released map reads the 33 numbers and the floor gap
(floor_gap.py).

The mirror reflects the robot through its sagittal plane. Left and right joints swap. Roll and yaw joints change sign;
pitch joints, knees and elbows keep it. In a vector y changes sign; in the angular momentum, an axial vector, x and z
change sign and y stays.
"""
import numpy as np

JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
          "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
          "waist_yaw", "waist_roll", "waist_pitch", "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
          "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow"]


def _partner(name):
  """The same joint on the other side (a waist joint is its own partner)."""
  return name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")


JOINT_PERM = np.array([JOINTS.index(_partner(n)) for n in JOINTS])
JOINT_SIGN = np.array([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in JOINTS])
N_FEATURES = 33


def zyx(yaw, pitch, roll):
  """Rotation matrices (..., 3, 3) from yaw, pitch, roll (rad): Rz(yaw) Ry(pitch) Rx(roll), body to world."""
  cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
  R = np.empty(np.shape(yaw) + (3, 3))
  R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
  R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
  R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sp, cp * sr, cp * cr
  return R


def features(x35, speeds=None):
  """x35: (n, 35) or (35,) planner states. speeds: optional (n, 23) joint speeds. Returns (n, 33) or (n, 56)."""
  x = np.atleast_2d(np.asarray(x35, float))
  R = zyx(x[:, 9], x[:, 10], x[:, 11])
  Rt = np.swapaxes(R, 1, 2)
  g = Rt @ np.array([0.0, 0.0, -1.0])
  lin = np.einsum("nij,nj->ni", Rt, x[:, 0:3])
  ang = np.einsum("nij,nj->ni", Rt, x[:, 3:6])
  f = np.concatenate([g, lin, ang, x[:, 8:9], x[:, 12:35]], axis=1)
  if speeds is not None:
    f = np.concatenate([f, np.atleast_2d(speeds)], axis=1)
  return f


def mirror_matrix(n_features=N_FEATURES):
  """The mirror as a signed permutation matrix P: mirror(f) = f @ P.T, for 33 features (or 56, with joint speeds)."""
  sign = np.ones(n_features)
  perm = np.arange(n_features)
  sign[[1, 4, 6, 8]] = -1.0               # gravity y, linear momentum y, angular momentum x and z
  perm[10:33] = 10 + JOINT_PERM
  sign[10:33] = JOINT_SIGN[JOINT_PERM]    # mirrored joint i = sign_i x original joint perm_i
  if n_features == 56:
    perm[33:56] = 33 + JOINT_PERM
    sign[33:56] = JOINT_SIGN[JOINT_PERM]
  P = np.zeros((n_features, n_features))
  P[np.arange(n_features), perm] = sign
  return P


# The mirror of train.py's optional --kin inputs: the heights of the left sole, right sole, left hand ball and right
# hand ball, and the velocities of the same four points (x, y, z each) in the heading frame.
HEIGHT_PERM, HEIGHT_SIGN = np.array([1, 0, 3, 2]), np.ones(4)
VEL_PERM = np.concatenate([np.arange(3, 6), np.arange(0, 3), np.arange(9, 12), np.arange(6, 9)])
VEL_SIGN = np.tile([1.0, -1.0, 1.0], 4)


def block_mirror(P, perm, sign):
  """The mirror of features with extra columns appended: P for the first columns, (perm, sign) for the new ones."""
  n, k = P.shape[0], len(perm)
  Q = np.zeros((n + k, n + k))
  Q[:n, :n] = P
  Q[n + np.arange(k), n + perm] = sign
  return Q


def mirror_x35(x35, speeds=None):
  """The mirror of planner states themselves, in world axes. Returns the mirrored states and joint speeds (or None)."""
  x = np.atleast_2d(np.asarray(x35, float)).copy()
  M = np.diag([1.0, -1.0, 1.0])
  R = zyx(x[:, 9], x[:, 10], x[:, 11])
  Rm = M @ R @ M
  out = x.copy()
  out[:, 0:3] = x[:, 0:3] @ M.T
  out[:, 3:6] = -(x[:, 3:6] @ M.T)
  out[:, 6:9] = x[:, 6:9] @ M.T
  out[:, 9] = np.arctan2(Rm[:, 1, 0], Rm[:, 0, 0])
  out[:, 10] = np.arcsin(np.clip(-Rm[:, 2, 0], -1, 1))
  out[:, 11] = np.arctan2(Rm[:, 2, 1], Rm[:, 2, 2])
  out[:, 12:35] = JOINT_SIGN * x[:, 12 + JOINT_PERM]
  ms = None if speeds is None else JOINT_SIGN * np.atleast_2d(speeds)[:, JOINT_PERM]
  return out, ms
