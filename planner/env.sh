# Settings of the trajectory-optimization planner. Source this before running anything in planner/scripts or planner/python:
#
#   export PLANNER_BASE=<ROS workspace with OCS2 and wb_humanoid_mpc, built>     (default: ~/wb_ws)
#   export PLANNER_WS=<workspace for this planner, created by scripts/build.sh>  (default: ~/recovery_planner_ws)
#   export PLANNER_TILT=0                                                        (0, 45 or -45, see below)
#   source planner/env.sh
#
# The robot: 23 joints, the six wrist joints locked at zero, and a ball on the end of each forearm.

_here=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
export PLANNER_ROOT=$_here
export PLANNER_BASE=${PLANNER_BASE:-$HOME/wb_ws}
export PLANNER_WS=${PLANNER_WS:-$HOME/recovery_planner_ws}

# The chart. The state uses yaw, pitch and roll of a root frame, which break down 90 degrees of pitch away from its centre. The root
# frame is the pelvis frame, or the pelvis frame pitched back by 45 or -45 degrees for falls forward or backward.
export PLANNER_TILT=${PLANNER_TILT:-0}
case $PLANNER_TILT in
  0)   export URDF=$PLANNER_ROOT/model/g1_ball.urdf     CHART=t0  ;;
  45)  export URDF=$PLANNER_ROOT/model/g1_ball_p45.urdf CHART=p45 ;;
  -45) export URDF=$PLANNER_ROOT/model/g1_ball_m45.urdf CHART=m45 ;;
  *) echo "PLANNER_TILT must be 0, 45 or -45"; return 1 ;;
esac
export WORKDIR=${PLANNER_CODEGEN:-$PLANNER_WS/generated}/$CHART   # generated derivative code, one folder per chart
export TASK=$PLANNER_ROOT/model/task.info                # cost weights and solver settings
export REF=$PLANNER_ROOT/model/reference.info            # the standing pose, for the floor's height
export PLANNER_MOTORS=$PLANNER_ROOT/model/motors.csv     # peak torque, top speed and rotor inertia per motor
export PLANNER_SHAPES=$PLANNER_ROOT/model/shapes_ball.csv   # collision shapes

# --- model and floor
export G1_DT=0.01                                        # s: the solver's step
export G1_HORIZON=1.6                                    # s: the plan's length
export G1_INTEGRATOR=EULER                               # semi-implicit Euler, one force evaluation per step
export G1_K=10000 G1_DN=600 G1_D0=0.01 G1_CT=400 G1_W=0.002   # spring floor: stiffness per point, damper and its fade-in depth, sliding viscosity, surface width
export G1_MU=0.6                                         # friction
export G1_FLOOR=auto                                     # the floor's height is where the standing robot rests on its springs

# --- rules: the score checks the real limit, the solver aims a little inside it
export G1_VMAX_SCALE=0.95                                # joint speed, share of the motor's top speed (score: 1.0)
export G1_TORQUE_SCALE=0.95                              # motor torque, share of the peak (score: 1.0)
export G1_TORQUE_SPEED=1 PLANNER_RULE_DC=1               # the torque limit falls with speed, as on the real motor
export G1_TORQUE_HOLD=0 PLANNER_RULE_TORQUE=full         # full motor torque: holding plus limb and rotor acceleration
export G1_SHARE_HOLD=0
export PLANNER_RULE_WRIST=0                              # the wrist motors are not used
export G1_ZERO_START_SPEEDS=${G1_ZERO_START_SPEEDS:-1}   # plan from zero joint speeds ...
export G1_TORQUE_FREE_FIRST=${G1_TORQUE_FREE_FIRST:-1}   # ... with no motor rule at the first moment, so a plan depends on the pose and momentum alone
export PLANNER_TORQUE_FREE_FIRST=$G1_TORQUE_FREE_FIRST
export G1_DV_FREE_FIRST=1 PLANNER_DV_FREE_FIRST=1        # only used with a table of joint acceleration caps (PLANNER_DV_CAPS), off by default
export G1_DV_SCALE=0.95 G1_DV_COLUMN=cap_rad_s2 PLANNER_DV_COLUMN=cap_rad_s2
export G1_AMAX=0                                         # no single cap on joint acceleration
export G1_PITCH_MAX=1.2                                  # rad: keeps a plan inside its chart (not scored)
export G1_TILT_MAX=0                                     # no limit on the pelvis's tilt
export G1_SINK_MAX=0.03                                  # m: deepest sink of a contact point (score: 0.035)
export G1_TRAVEL_MAX=0.04 G1_SLIDE_MAX=0                 # m: how far a loaded contact may slide over the plan (score: 0.05)
export G1_CLEAR=1 G1_CLEAR_MU=1e5                        # every shape but the feet and the right hand stays off the floor; limbs stay clear of each other
export G1_CLEAR_MARGIN=0.02 G1_PAIR_MARGIN=0.01          # m: where the price of those rules starts
export G1_CLEAR_RAMP=0.0001,0.001,0.01,0.1 G1_RAMP_ROUNDS=50   # a cold solve raises the limb rules' price in steps
export G1_TIGHTEN=0 G1_TIGHTEN_ROUNDS=100 G1_TIGHTEN_FACTOR=10   # a second solve at a higher price, off
export G1_INIT_LIFT=1                                    # the first guess rides on the floor instead of passing through it
export G1_FINAL_LIMITS=1                                 # joint ranges also hold at the last moment
export G1_MIN_SUPPORT=0                                  # moments without contact are allowed
export G1_FLAT=1 G1_RULE_K=1000                          # a rule that holds costs nothing; strength of the price

# --- the end of the plan: a held three-point stance
export G1_END_STANCE=1 G1_END_WINDOW=0.2                 # both soles and the hand on the floor over the last 0.2 s
export G1_END_PALM=-0.003                                # m: the hand pressed 3 mm into the floor's springs
export G1_HOLD_COM=0 G1_HOLD_POSE=0 G1_HOLD_MOMENTUM=0.015 G1_HOLD_REST=0.05   # at rest

# --- costs
export G1_SEED=$PLANNER_ROOT/model/stance_seed.csv       # the stance the pose cost pulls toward, and the first guess walks to
export G1_INIT=walk
export G1_R_TAU=0.01                                     # smooth torques
export G1_R_ACC=1e-5                                     # small cost on joint acceleration

# --- starting from another state's plan
export G1_HANDOVER=0.4                                   # s: a plan given to another start state is moved there, and the rest of the difference blends in over this time
export G1_CHAIN_GOOD=1                                   # only good plans are passed on
export G1_PLANTED_START=0                                # start files carry joint speeds (58 numbers per row)

# --- solver
export G1_ROUNDS_B=400 G1_CHUNK=25 G1_PATIENCE=6
export G1_DYN_TOL=2e-5 G1_REPLAY_LOOP=0 G1_CLOSE_ROUNDS=0
export G1_G_MIN=1e-2 G1_G_MAX=1e-1
