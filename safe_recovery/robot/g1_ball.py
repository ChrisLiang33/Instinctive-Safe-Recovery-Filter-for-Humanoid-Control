"""The Unitree G1 of this repo, for mjlab: ball-shaped hands, locked wrists, motors with a torque-speed line.

It is built from mjlab's own G1 (src/assets/robots/unitree_g1/g1_constants.py, imported and not edited) and matches the
robot of the trajectory-optimization planner (planner/model/), so both see the same body, contacts and motor limits:
  wrists    the six wrist joints are removed, which leaves 23 joints. Each forearm, wrist and hand is one rigid piece on
            the elbow. The link masses stay; the stock hand's 0.25 kg stands in for the mass of the padded ball.
  ball      on each arm the wrist and hand collision shapes are replaced by one ball of radius BALL_R, centred BALL_X
            along the x axis of the wrist pitch link, 16.1 cm from the elbow. A visual ball replaces the hand's mesh.
  friction  mjlab's G1 gives every shape but the feet a frictionless contact (condim 1). The balls carry load, so they
            get the same contact as the feet: condim 3, sliding friction 0.6, priority 1.
  motors    mjlab's DcMotorActuator replaces its position actuator, with the same stiffness, damping, rotor inertia and
            peak torque. The available torque is the peak at rest and falls linearly to zero at the motor's top speed
            while the motor drives the motion; it is the full peak while the motor brakes. Peaks and top speeds are
            mjlab's own, the same numbers as planner/model/motors.csv.

Usage:
    from safe_recovery.robot.g1_ball import get_g1_ball_robot_cfg, ball_tracking_env_cfg, BALL_ACTION_SCALE, register
    register()      # adds the task "G1-BallHand-Tracking": the G1 tracking task without state estimation, on this robot
"""
import mujoco
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from src.assets.robots.unitree_g1 import g1_constants as g1

BALL_X, BALL_R = 0.023, 0.05          # m; keep equal to the balls in shapes_ball.csv
SIDES = ("left", "right")
WRISTS = tuple(f"{s}_wrist_{j}_joint" for s in SIDES for j in ("roll", "pitch", "yaw"))
TASK = "G1-BallHand-Tracking"


def _find(items, name):
  for item in items:
    if item.name == name:
      return item
  raise KeyError(name)


def get_ball_spec() -> mujoco.MjSpec:
  """The MuJoCo spec of the G1 with ball hands and without wrist joints."""
  spec = g1.get_spec()
  for side in SIDES:
    wrist = _find(spec.geoms, f"{side}_wrist_collision")
    proto = dict(contype=wrist.contype, conaffinity=wrist.conaffinity, group=wrist.group, condim=wrist.condim, priority=wrist.priority)
    body = _find(spec.bodies, f"{side}_wrist_pitch_link")
    visual = dict(group=2)
    spec.delete(wrist)
    spec.delete(_find(spec.geoms, f"{side}_hand_collision"))
    for g in list(spec.geoms):                          # the rubber hand's visual geom
      if g.meshname == f"{side}_rubber_hand":
        visual = dict(group=g.group)
        spec.delete(g)
    ball = body.add_geom()
    ball.name = f"{side}_hand_ball_collision"
    ball.type = mujoco.mjtGeom.mjGEOM_SPHERE
    ball.size = [BALL_R, 0.0, 0.0]
    ball.pos = [BALL_X, 0.0, 0.0]
    for k, v in proto.items():
      setattr(ball, k, v)
    look = body.add_geom()                              # the visual ball: no contact, no mass
    look.name = f"{side}_hand_ball_visual"
    look.type = mujoco.mjtGeom.mjGEOM_SPHERE
    look.size = [BALL_R, 0.0, 0.0]
    look.pos = [BALL_X, 0.0, 0.0]
    look.rgba = [0.85, 0.85, 0.8, 1.0]
    look.group, look.contype, look.conaffinity = visual["group"], 0, 0
    look.density = 0.0
    ball.density = 0.0                                  # shapes carry no mass; the links keep their own inertias
  for name in WRISTS:
    spec.delete(_find(spec.joints, name))
  return spec


def _dc(names, stiffness, damping, peak, top, armature):
  """One motor group: peak torque in N m, top speed in rad/s, armature (reflected rotor inertia) in kg m^2."""
  return DcMotorActuatorCfg(target_names_expr=names, stiffness=stiffness, damping=damping, effort_limit=peak,
                            saturation_effort=peak, velocity_limit=top, armature=armature)


# mjlab's G1 motor groups without the wrists. The ankles and the waist's pitch and roll have two 5020 motors each.
A5020, A14, A22 = g1.ACTUATOR_5020, g1.ACTUATOR_7520_14, g1.ACTUATOR_7520_22
BALL_ACTUATORS = (
  _dc((".*_elbow_joint", ".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint"),
      g1.STIFFNESS_5020, g1.DAMPING_5020, A5020.effort_limit, A5020.velocity_limit, A5020.reflected_inertia),
  _dc((".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"),
      g1.STIFFNESS_7520_14, g1.DAMPING_7520_14, A14.effort_limit, A14.velocity_limit, A14.reflected_inertia),
  _dc((".*_hip_roll_joint", ".*_knee_joint"),
      g1.STIFFNESS_7520_22, g1.DAMPING_7520_22, A22.effort_limit, A22.velocity_limit, A22.reflected_inertia),
  _dc(("waist_pitch_joint", "waist_roll_joint"),
      g1.STIFFNESS_5020 * 2, g1.DAMPING_5020 * 2, A5020.effort_limit * 2, A5020.velocity_limit, A5020.reflected_inertia * 2),
  _dc((".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
      g1.STIFFNESS_5020 * 2, g1.DAMPING_5020 * 2, A5020.effort_limit * 2, A5020.velocity_limit, A5020.reflected_inertia * 2),
)
# rad of joint target per unit of action: a quarter of the angle error that would ask for the peak torque
BALL_ACTION_SCALE = {n: 0.25 * a.effort_limit / a.stiffness for a in BALL_ACTUATORS for n in a.target_names_expr}

FEET = r"^(left|right)_foot[1-7]_collision$"
BALLS = r"^(left|right)_hand_ball_collision$"
BALL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={FEET: 3, BALLS: 3, ".*_collision": 1},
  priority={FEET: 1, BALLS: 1},
  friction={FEET: (0.6,), BALLS: (0.6,)},
)


def get_g1_ball_robot_cfg() -> EntityCfg:
  return EntityCfg(init_state=g1.HOME_KEYFRAME, collisions=(BALL_COLLISION,), spec_fn=get_ball_spec,
                   articulation=EntityArticulationInfoCfg(actuators=BALL_ACTUATORS, soft_joint_pos_limit_factor=0.9))


def ball_tracking_env_cfg(play: bool = False):
  """Unitree's G1 flat-ground tracking task without state estimation, on the ball-hand robot."""
  from src.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
  cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=False, play=play)
  cfg.scene.entities = {"robot": get_g1_ball_robot_cfg()}
  cfg.actions["joint_pos"].scale = BALL_ACTION_SCALE
  return cfg


def register():
  """Registers the task TASK with mjlab, with Unitree's tracking PPO settings."""
  from mjlab.tasks.registry import register_mjlab_task
  from src.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
  from src.tasks.tracking.rl import MotionTrackingOnPolicyRunner
  register_mjlab_task(task_id=TASK, env_cfg=ball_tracking_env_cfg(), play_env_cfg=ball_tracking_env_cfg(play=True),
                      rl_cfg=unitree_g1_tracking_ppo_runner_cfg(), runner_cls=MotionTrackingOnPolicyRunner)
