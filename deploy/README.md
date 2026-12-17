# On the robot

> **Read this first.** The controller drives the robot into the floor on purpose. Test in simulation, then on a gantry. Keep people clear and keep the emergency stop in
> your hand. Pad the hands: the policy was trained with a ball on the end of each forearm. You use this at your own risk.

This folder adds the filter to Unitree's `g1_ctrl`, the C++ program in [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) that runs policies on the G1.

```
unitree_rl_mjlab.patch   small changes to four existing files
unitree_rl_mjlab/        new files, in the same folders as in that repository
joints.csv               the 23 joints: motor number, default angle, action scale, gains, limits
```

## Install

```bash
git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git
cd unitree_rl_mjlab && git checkout 1425b15
git apply <this repository>/deploy/unitree_rl_mjlab.patch
cp -r <this repository>/deploy/unitree_rl_mjlab/. .
```

Then add two files under `deploy/robots/g1/config/policy/safe_recovery/`:

- `exported/policy_deploy.onnx`, your network, from `safe_recovery/student/export_onnx.py`;
- `params/motion.npz`, a motion in the format of `safe_recovery/robot/convert_motion.py`. It should start from the FixStand pose with the pelvis upright.

`g1_ctrl` loads every state at start-up, so it stops if one of these files is missing. If you only want teleoperation, remove `Recovery_Motion` from `deploy/robots/g1/config/config.yaml`.

Build `g1_ctrl` as that repository's README says.

For a first test use `unitree_mujoco` with `scene_g1_ball.xml`, the G1 with ball hands. Keep its 2 ms time step. At 5 ms the motor loop reads sensors that are one step old, and the robot falls.

## Use

| State | Enter from FixStand | Command |
|---|---|---|
| `Recovery_Motion` | RB + X, or key `1` | a motion file |
| `Recovery_Teleop` | RB + Y, or key `5` | a live teleoperation stream |

- **Reset the latch:** LB + Y, or `r`.
- **Leave to Passive:** LT + B, or `p`. The motors go limp, so the robot drops if nothing holds it.
- FixStand does not balance. Keep the gantry loaded until the recovery state runs.
- Each run writes a log to `log/`: h, the latch, the raw sensors and the actions.

## The network

`policy_deploy.onnx` is one 20 ms tick, with the latch rule inside.

| | Name | Shape | Meaning |
|---|---|---|---|
| in | `obs` | 1 x 635 | the last 5 readings of 127 numbers, oldest first |
| in | `latch` | 1 x 1 | the latch before this tick. 0 at the start and after a reset |
| out | `action` | 1 x 23 | joint targets = default + scale x action |
| out | `h_hat` | 1 x 1 | the network's own safety value. Below 0 is safe |
| out | `latch_out` | 1 x 1 | the latch after this tick. Feed it back as `latch` |

The latch turns on at the first tick with `h_hat` at or above 0 and stays on until it is reset.

### One reading, 127 numbers

| Columns | What | Notes |
|---|---|---|
| 0-22 | commanded joint angles | in the order of `joints.csv` |
| 23-45 | commanded joint speeds | |
| 46-51 | the commanded torso orientation seen from the robot's torso | first two columns of the rotation matrix, row by row |
| 52-54 | pelvis gyro | rad/s |
| 55-77 | joint angles minus the default pose | |
| 78-100 | joint speeds | |
| 101-123 | the last action | raw network output, zeros at the start |
| 124-126 | gravity direction in the pelvis frame | (0, 0, -1) when upright |

Feed raw sensor values and add no noise. On the first tick the same reading fills all 5 slots.

### Easy mistakes

- **The torso needs all three waist joints:** `torso = pelvis IMU x Rz(waist yaw) x Rx(waist roll) x Ry(waist pitch)`. Code written for the 23-motor G1 uses only the yaw.
- **The 23 joints are not those of Unitree's 23-motor G1.** Here they are motors 0 to 18 and 22 to 25 of the 29-motor robot: legs, full waist, shoulders and elbows.
- **The waist must be unlocked.** The policy was trained with waist roll and pitch free.
- **The six wrist motors are not controlled by the network.** Brace them and hold them at 0.
- **The action jumps on the tick where the latch turns on,** about 5 to 7 times more than on a normal tick. The policy was trained that way. Do not smooth it without testing, since smoothing
  delays the catch.
- **The knee limit in training was 139 N m.** Check it against your robot's own limit.

## The teleoperation stream

`Recovery_Teleop` listens to the DDS topic `rt/mimic_obs` (`MimicObs_.idl`), about 100 frames per second:

```
timestamp_us       microseconds when sent. 0 means stale
action_mimic[35]   vx, vy, z, roll, pitch, yaw speed, then 29 joint angles in motor order
valid              not used
```

This is the 35-number command layout of TWIST2. `vx`, `vy`, `z` and the wrist angles are ignored. When no fresh frame arrives for 200 ms, the command blends to the default pose over 1 s and holds it. The program that
turns a VR headset's output into this message is not part of this repository. Smooth the operator's command there, not here.
