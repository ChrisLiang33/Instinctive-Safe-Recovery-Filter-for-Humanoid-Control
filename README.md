# Instinctive Safe Recovery Filter for Humanoid Control

Code for the paper *Instinctive Safe Recovery Filter for Humanoid Control* by Xianmai Liang and Ryan Cosner.

A humanoid that follows an operator's motion also follows the operator's mistakes. This project trains a filter that sits inside
the motion tracker of a Unitree G1. While the robot is safe it follows the command. When a fall can no longer be avoided by
tracking, it hands over to a learned backup policy that catches the fall in a three-point stance: two feet and one hand.

At run time the whole filter is **one small network** that reads only the robot's own sensors and the command, plus a
**one-bit latch**. One step takes less than 0.1 ms on one CPU core.

![Overview](docs/overview.png)

## How it works

| Stage | What is trained | Code |
|---|---|---|
| 1. Backup policy | An RL policy that catches falls in a three-point stance. Trajectory-optimization plans seed some of its training starts. | [`planner/`](planner), [`safe_recovery/backup/`](safe_recovery/backup) |
| 2. Safety map | A network h(x) that says whether the backup policy can still catch the robot from here. It is a control barrier-value function, learned from rollouts of the backup policy. | [`safe_recovery/safety_map/`](safe_recovery/safety_map) |
| 3. Boundary-aware tracker | A motion tracker rewarded for slowing down near the edge of the safe set, trained with the switch to the backup in the loop. | [`safe_recovery/tracker/`](safe_recovery/tracker) |
| 4. Student | Stages 1 to 3 distilled with DAgger into one network that needs no state estimate. | [`safe_recovery/student/`](safe_recovery/student) |

**The sign of h.** In the code and in this README, h < 0 is safe, h = 0 is the boundary, h > 0 is unsafe. The paper uses the
standard sign of a control barrier value function instead, h > 0 safe, so the code's h is minus the paper's h.

**The switch.** The teacher of stage 4 blends from the tracker to the backup policy as h goes from -0.03 to 0. Once h reaches 0, a latch keeps
the backup policy in charge until the operator resets it. The student gives its own estimate of h and has the same latch.

## Results in simulation

The distilled student against the three-network filter it was distilled from (its teacher, which reads the true simulator state). "Caught" means that nothing but the
feet and the ball hands touched the floor.

| Test | Student, no delay | Student, 30 ms delay | Teacher, no delay | Teacher, 30 ms delay |
|---|---|---|---|---|
| 250 N pushes in mid-stride, caught | 97.0% | 90.6% | 95.8% | 90.3% |
| Falls in motion-capture clips, caught | 87.5% | 81.2% | 87.8% | 83.3% |
| Commanded falls, caught | 97.8% | 86.7% | 96.7% | 90.0% |
| Ordinary clips with a false hand-over (lower is better) | 3.6% | 7.0% | 1.6% | 4.1% |

Each number pools 222 to 2,726 runs over three seeds or four start sets. Differences of one to three points are within the noise.

**Known limits**
- The student hands over about twice as often as its teacher when nothing is wrong.
- Catches are hard on the arm. In the mid-stride push tests, a shoulder motor reached 95% of its peak torque in 32% of runs without delay and in 48% at 30 ms.
- A deep squat can be mistaken for a fall: 9% of the squat commands without delay and 15% at 30 ms ended in a hand-over.

## What is in this repository

```
safe_recovery/        the Python package
  robot/              the G1 with ball hands, motion clips
  backup/             stage 1: the backup policy's environment, start states and training
  safety_map/         stage 2: state collection, labels, map training and checks
  tracker/            stage 3: barrier rewards, the switch, tracker training
  student/            stage 4: distillation, export to TorchScript and ONNX, a CPU runtime
  evaluation/         the simulation tests and their summary table
planner/              the trajectory-optimization planner (C++ with OCS2, and Python tools)
deploy/               the controller state for Unitree's g1_ctrl
scripts/              fetch and convert the clips, run the tests
docs/training.md      the full recipe, with every setting of the paper's models
```

**Not included:** trained weights, the motion data, and the bridge from the VR headset to the robot.

## Install

The training code runs on top of Unitree's [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab), which brings
MuJoCo Warp, mjlab and RSL-RL. You need Linux and an NVIDIA GPU.

1. Install unitree_rl_mjlab from its own instructions, at commit `1425b15`.
2. In the same environment, install this package:

```bash
git clone https://github.com/ChrisLiang33/Instinctive-Safe-Recovery-Filter-for-Humanoid-Control.git
cd Instinctive-Safe-Recovery-Filter-for-Humanoid-Control
pip install -e . --no-deps
```

We used Python 3.11, mjlab 1.2.0, MuJoCo 3.5.0, mujoco-warp 3.5.0, rsl-rl-lib 5.0.1 and PyTorch 2.15.0.

The planner is separate and optional. See [planner/README.md](planner/README.md).

## Quick start

Download the 40 motion clips and convert them for the ball-hand robot:

```bash
bash scripts/fetch_clips.sh
bash scripts/convert_clips.sh
```

Train the base motion tracker, the starting point of everything else:

```bash
python -m safe_recovery.tracker.train_base data/all_clips.npz --run base --iterations 20000
```

From there follow [docs/training.md](docs/training.md). With a trained tracker, safety map and backup policy, distillation is
one command:

```bash
python -m safe_recovery.student.train data/all_clips.npz --map map.pt --driver tracker.pt --backup backup.pt --blend -0.03 --out runs/student
```

Test a controller:

```bash
MAP=map.pt BASE=base.pt HANDOVER=data/handover.npz bash scripts/evaluate.sh student:runs/student/student_2000.pt student
```

## On the robot

[deploy/README.md](deploy/README.md) describes the ONNX file, the 127 sensor readings, the latch, and how to add the controller to
Unitree's `g1_ctrl`.

> **This is research code that drives a 35 kg robot into deliberate floor contact.** It can fall, hit people and break itself. Start in
> simulation, then on a gantry. Keep people clear and keep the emergency stop in your hand. The hands need padding: the policy was
> trained with a ball on the end of each forearm. You use it at your own risk.

## Citation

```bibtex
@misc{liang2026instinctive,
  title  = {Instinctive Safe Recovery Filter for Humanoid Control},
  author = {Liang, Xianmai and Cosner, Ryan},
  year   = {2026}
}
```

## Licence

Copyright 2026 Xianmai Liang and Ryan Cosner.

This code is released under the [Apache License 2.0](LICENSE). Parts that come from other projects keep their own licences and
copyright, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Thanks

This project builds on [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab), [mjlab](https://github.com/mujocolab/mjlab),
[RSL-RL](https://github.com/leggedrobotics/rsl_rl), [OCS2](https://github.com/leggedrobotics/ocs2), wb_humanoid_mpc and the LAFAN1 motions
retargeted by Unitree.
