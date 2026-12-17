"""The robot for the Python side of the planner: a Unitree G1 with 23 joints, locked wrists and a ball for each hand.

It reads the same robot file as the C++ planner but gives it a free-flying root with a quaternion, so no attitude breaks
it down. It holds what the scorer needs: the pelvis's rotation, the places of the contacts, the clearances between the
collision shapes, the body's velocity from its momentum, and the torque of every motor. The motor torque is written here
independently of the planner, in other coordinates, so the two check each other.

A state x is the planner's 35 numbers:
  0:3    the linear momentum per unit mass, world axes (m/s)
  3:6    the angular momentum per unit mass about the centre of mass, world axes (m^2/s)
  6:9    the pelvis's position (m)
  9:12   the pelvis's yaw, pitch and roll (rad)
  12:35  the 23 joint angles (rad)

Needs pinocchio. PLANNER_SHAPES, set by planner/env.sh, names the collision shapes.
"""
import csv
import os

import numpy as np
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")
URDF = os.path.join(MODEL, "g1_ball.urdf")
MOTORS = os.path.join(MODEL, "motors.csv")
G = 9.81
WRISTS = ["left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
          "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
SHAPES = os.environ.get("PLANNER_SHAPES") or os.path.join(MODEL, "shapes_ball.csv")
# The soles' contact frames: name, parent joint, place in the parent joint's frame (as in planner/model/task.info).
CONTACTS = [("foot_l_contact", "left_ankle_roll_joint", np.array([0.035, 0.0, -0.035])),
            ("foot_r_contact", "right_ankle_roll_joint", np.array([0.035, 0.0, -0.035]))]
# The third contact, hand_r_contact, is the right hand, called the palm in the code. With the ball hand it is one spring
# point at the ball's centre, and the floor touches the ball at its lowest point. A capsule-shaped hand would have two
# spring points, the centres of its two end balls.
SOLE = (0.09, 0.03)   # half length and half width of a sole's contact rectangle, in the foot frame (m)
CORNERS = [np.array([sx * SOLE[0], sy * SOLE[1], 0.0]) for sx in (-1, 1) for sy in (-1, 1)]


def load_shapes(path=SHAPES):
  """The collision shapes: name, link, group, side, radius, the two ends a and b of the capsule (link frame, m), and three
  flags: floor (may not touch the floor), pair (checked against other limbs) and palm (the contact hand)."""
  shapes = []
  for r in csv.DictReader(open(path)):
    shapes.append(dict(name=r["name"], link=r["link"], group=r["group"], side=r["side"], radius=float(r["radius"]),
                       a=np.array([float(r["ax"]), float(r["ay"]), float(r["az"])]), b=np.array([float(r["bx"]), float(r["by"]), float(r["bz"])]),
                       floor=r["floor"] == "1", pair=r["pair"] == "1", palm=r["palm"] == "1"))
  for s in shapes:
    s["ball"] = bool(np.linalg.norm(s["a"] - s["b"]) < 1e-12)
  return shapes


def segment_distance(p1, q1, p2, q2):
  """The exact distance between the segments p1 q1 and p2 q2 (Ericson, Real-Time Collision Detection, 5.1.9)."""
  d1, d2, r = q1 - p1, q2 - p2, p1 - p2
  a, e, f, c, b = d1 @ d1, d2 @ d2, d2 @ r, d1 @ r, d1 @ d2
  denom = a * e - b * b
  s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1e-10 else 0.0
  t = (b * s + f) / e
  if t <= 0.0:
    t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
  elif t >= 1.0:
    t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
  return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def zyx_to_rotation(yaw, pitch, roll):
  """The body-to-world rotation Rz(yaw) Ry(pitch) Rx(roll), angles in rad."""
  cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
  return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                   [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                   [-sp, cp * sr, cp * cr]])


def rotation_to_zyx(R):
  """Yaw, pitch and roll (rad) of a rotation. At a pitch of 90 degrees the roll is set to 0."""
  s = float(np.clip(-R[2, 0], -1.0, 1.0))
  if abs(s) > 1 - 1e-12:
    return np.array([np.arctan2(-R[0, 1], R[1, 1]), np.arcsin(s), 0.0])
  return np.array([np.arctan2(R[1, 0], R[0, 0]), np.arcsin(s), np.arctan2(R[2, 1], R[2, 2])])


class Robot:
  def __init__(self, urdf=URDF, motors=MOTORS, lock_wrists=True, shapes=SHAPES):
    """lock_wrists=False keeps all 29 joints; the planner locks the six wrist joints at zero."""
    full = pin.buildModelFromUrdf(urdf, pin.JointModelFreeFlyer())
    self.model = pin.buildReducedModel(full, [full.getJointId(n) for n in WRISTS], pin.neutral(full)) if lock_wrists else full
    m = self.model
    for name, parent, place in CONTACTS:
      m.addFrame(pin.Frame(name, m.getJointId(parent), m.getFrameId(parent), pin.SE3(np.eye(3), place), pin.FrameType.FIXED_JOINT))
    # the collision shapes, each on its link's frame, and the palm's contact frame at the far end of the right hand
    self.shapes = load_shapes(shapes)
    for s in self.shapes:
      assert m.existFrame(s["link"]), f"the robot file has no link {s['link']}"
      s["frame"] = m.getFrameId(s["link"])
    hand = next(s for s in self.shapes if s["palm"])
    link = m.frames[hand["frame"]]
    joint = link.parentJoint if hasattr(link, "parentJoint") else link.parent      # the joint the hand rides on (the elbow: the wrists are locked)
    far, near = link.placement.act(hand["a"]), link.placement.act(hand["b"])       # in that joint's frame
    self.ball_hand = bool(np.linalg.norm(far - near) < 2e-3)                       # the ball hand is one ball, written as a capsule 1 mm long
    if self.ball_hand:
      far = near = 0.5 * (far + near)
    m.addFrame(pin.Frame("hand_r_contact", joint, m.getFrameId(m.names[joint]), pin.SE3(np.eye(3), far), pin.FrameType.FIXED_JOINT))
    self.palm_translation = far.copy()
    # every contact's spring points (in its frame's axes) and their radius: four corners per sole, and the hand's ball
    self.contact_points = [(CORNERS, 0.0), (CORNERS, 0.0), ([np.zeros(3)] if self.ball_hand else [np.zeros(3), near - far], hand["radius"])]
    self.floor_shapes = [i for i, s in enumerate(self.shapes) if s["floor"]]
    limb = lambda s: s["pair"] and s["group"] in ("leg", "foot")
    self.pairs = [(i, j) for i, a in enumerate(self.shapes) for j, b in enumerate(self.shapes)
                  if (a["pair"] and a["group"] == "arm" and limb(b)) or (limb(a) and limb(b) and a["side"] == "left" and b["side"] == "right")]
    self.clear_names = []
    for i in self.floor_shapes:
      self.clear_names += ["floor:" + self.shapes[i]["name"]] + ([] if self.shapes[i]["ball"] else ["floor:" + self.shapes[i]["name"] + ":b"])
    self.clear_names += [self.shapes[i]["name"] + "|" + self.shapes[j]["name"] for i, j in self.pairs]
    self.data = m.createData()
    self.nj = m.nv - 6
    self.joints = [m.names[i] for i in range(2, m.njoints)]
    self.mass = pin.computeTotalMass(m)
    self.contact_ids = [m.getFrameId(n) for n in ("foot_l_contact", "foot_r_contact", "hand_r_contact")]
    table = {r["joint"]: r for r in csv.DictReader(open(motors))}
    self.torque_max = np.array([float(table[j]["effort_nm"]) for j in self.joints])
    self.speed_max = np.array([float(table[j]["velocity_rad_s"]) for j in self.joints])
    self.rotor = np.array([float(table[j]["rotor_inertia_kgm2"]) for j in self.joints])
    assert np.allclose(self.torque_max, m.effortLimit[6:]) and np.allclose(self.speed_max, m.velocityLimit[6:]), "motor table and robot file disagree"
    self.q_lo, self.q_hi = m.lowerPositionLimit[7:].copy(), m.upperPositionLimit[7:].copy()

  # ---- kinematics ----------------------------------------------------------------------------------------------------
  def q(self, x):
    """The free-flyer configuration (position, quaternion x y z w, joints) of a 35-number state."""
    R = zyx_to_rotation(*x[9:12])
    return np.concatenate([x[6:9], pin.Quaternion(R).coeffs(), x[12:12 + self.nj]])

  def place(self, x):
    """Forward kinematics at a state; returns each contact frame's (position, rotation) and the centre of mass."""
    q = self.q(np.asarray(x, float))
    pin.forwardKinematics(self.model, self.data, q)
    pin.updateFramePlacements(self.model, self.data)
    com = pin.centerOfMass(self.model, self.data, q)
    return [(self.data.oMf[i].translation.copy(), self.data.oMf[i].rotation.copy()) for i in self.contact_ids], com.copy()

  def point_bottoms(self, x=None):
    """Heights (world z, m) of the lowest point of every spring point, contact by contact: the four corners of each sole,
    then the hand's ball. Call it after place(), or give it the state x."""
    if x is not None:
      self.place(x)
    out = []
    for i, (points, radius) in zip(self.contact_ids, self.contact_points):
      M = self.data.oMf[i]
      out.append(np.array([(M.translation + M.rotation @ o)[2] - radius for o in points]))
    return out

  def clearances(self, floor_z):
    """Every row of the rule that the bodies stay clear (m), after place(x); a row is >= 0 when it is clear. First the
    lowest point of each end ball of every shape that must stay above the floor, then the gap between the two capsules of
    every limb pair. The rows match the planner's, and self.clear_names names them."""
    ends = {}
    for s in self.shapes:
      if s["floor"] or s["pair"]:
        M = self.data.oMf[s["frame"]]
        ends[s["name"]] = (M.translation + M.rotation @ s["a"], M.translation + M.rotation @ s["b"])
    rows = []
    for i in self.floor_shapes:
      s = self.shapes[i]
      a, b = ends[s["name"]]
      rows.append(a[2] - s["radius"] - floor_z)
      if not s["ball"]:
        rows.append(b[2] - s["radius"] - floor_z)
    for i, j in self.pairs:
      a, b = self.shapes[i], self.shapes[j]
      rows.append(segment_distance(*ends[a["name"]], *ends[b["name"]]) - a["radius"] - b["radius"])
    return np.array(rows)

  def frame(self, name):
    """Position of a named frame, after place()."""
    return self.data.oMf[self.model.getFrameId(name)].translation.copy()

  def frame_rotation(self, name):
    """Rotation of a named frame, after place()."""
    return self.data.oMf[self.model.getFrameId(name)].rotation.copy()

  # ---- dynamics ------------------------------------------------------------------------------------------------------
  def velocity(self, x, vj):
    """The generalized velocity (pelvis twist in its own frame, then the joint speeds vj) that has the state's momentum.
    Returns the configuration, that velocity and the centroidal momentum matrix."""
    q = self.q(np.asarray(x, float))
    A = pin.computeCentroidalMap(self.model, self.data, q).copy()
    vb = np.linalg.solve(A[:, :6], self.mass * np.asarray(x[:6], float) - A[:, 6:] @ vj)
    return q, np.concatenate([vb, vj]), A

  def motor_torque(self, x, vj, aj, wrenches):
    """The torque every motor must give (N m): to hold the pose against gravity and the contact wrenches, to speed the
    limbs up, and to speed its own rotor up. x: the 35 numbers; vj, aj: joint speeds (rad/s) and accelerations (rad/s^2);
    wrenches: per contact, 6 numbers in world axes, the force and the moment about the contact frame's origin.
    Returns (joint torques, base residual). The residual is the six rows of the free root; it is zero when the wrenches
    and the motion satisfy the momentum equation."""
    x = np.asarray(x, float)
    q, v, A = self.velocity(x, vj)
    m, d = self.model, self.data
    pin.forwardKinematics(m, d, q)
    pin.updateFramePlacements(m, d)
    com = pin.centerOfMass(m, d, q)
    hdot = np.array([0.0, 0.0, -self.mass * G, 0.0, 0.0, 0.0])
    for i, w in zip(self.contact_ids, wrenches):
      hdot[:3] += w[:3]
      hdot[3:] += np.cross(d.oMf[i].translation - com, w[:3]) + w[3:]
    dAv = pin.computeCentroidalMomentumTimeVariation(m, d, q, v, np.zeros(m.nv)).vector.copy()
    vdot = np.concatenate([np.linalg.solve(A[:, :6], hdot - dAv - A[:, 6:] @ aj), aj])
    tau = pin.rnea(m, d, q, v, vdot).copy()
    pin.computeJointJacobians(m, d, q)
    pin.updateFramePlacements(m, d)
    for i, w in zip(self.contact_ids, wrenches):
      J = pin.getFrameJacobian(m, d, i, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
      tau -= J.T @ w
    tau[6:] += self.rotor * aj
    return tau[6:], tau[:6]

  def holding_torque(self, x, wrenches):
    """The part of the motor torque that holds the pose against gravity and the contact wrenches, with no acceleration."""
    q = self.q(np.asarray(x, float))
    m, d = self.model, self.data
    tau = pin.computeGeneralizedGravity(m, d, q).copy()
    pin.computeJointJacobians(m, d, q)
    pin.updateFramePlacements(m, d)
    for i, w in zip(self.contact_ids, wrenches):
      tau -= pin.getFrameJacobian(m, d, i, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).T @ w
    return tau[6:]

  def momentum_rate(self, x, wrenches):
    """Rate of the momentum per unit mass (6 numbers) under gravity and the contact wrenches."""
    places, com = self.place(x)
    rate = np.array([0.0, 0.0, -self.mass * G, 0.0, 0.0, 0.0])
    for (p, _), w in zip(places, wrenches):
      rate[:3] += w[:3]
      rate[3:] += np.cross(p - com, w[:3]) + w[3:]
    return rate / self.mass

  def momentum(self, q, v):
    """Momentum per unit mass (6 numbers, about the centre of mass, world axes) of a free-flyer state."""
    return pin.computeCentroidalMomentum(self.model, self.data, q, v).vector.copy() / self.mass
