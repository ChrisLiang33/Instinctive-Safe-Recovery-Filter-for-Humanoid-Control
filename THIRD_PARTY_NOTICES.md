# Third-party material

The code of this repository is under the [Apache License 2.0](LICENSE). The material below comes from others and keeps its own licence.

## Included in this repository, in changed form

| Files | Based on | Licence |
|---|---|---|
| `safe_recovery/robot/convert_motion.py` | `scripts/csv_to_npz.py` of [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | Apache-2.0 |
| `deploy/unitree_rl_mjlab.patch` and the files in `deploy/unitree_rl_mjlab/` | the G1 deploy code and robot model of unitree_rl_mjlab, commit `1425b15` | Apache-2.0 |
| `planner/wb_humanoid_mpc.patch`, `planner/model/task.info`, `planner/model/reference.info` | [wb_humanoid_mpc](https://github.com/manumerous/wb_humanoid_mpc), commit `6fb34bb`. Copyright (c) 2025 Manuel Yves Galliker, Copyright (c) 2024 1X Technologies | BSD-3-Clause |
| `planner/model/g1_ball*.urdf`, `planner/model/motors.csv`, `planner/model/shapes_ball.csv`, `safe_recovery/robot/shapes_ball.csv`, `deploy/joints.csv` | the Unitree G1 robot model, as published in the two projects above | as above |

Each changed file says what it was made from. The licence texts are in [`licenses/`](licenses):
- [Apache-2.0](licenses/Apache-2.0.txt), the copy that comes with unitree_rl_mjlab
- [BSD-3-Clause](licenses/BSD-3-Clause-wb_humanoid_mpc.txt), the copy that comes with wb_humanoid_mpc

## Used, not included

| What | Licence |
|---|---|
| [mjlab](https://github.com/mujocolab/mjlab) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Apache-2.0 |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl) and [OCS2](https://github.com/leggedrobotics/ocs2) | BSD-3-Clause |
| Unitree's [LAFAN1 retargeting dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), downloaded by `scripts/fetch_clips.sh` | see the dataset's page. The motion capture underneath is Ubisoft's LAFAN1, CC BY-NC-ND 4.0 |

The 35-number teleoperation command follows the layout of [TWIST2](https://github.com/amazon-far/TWIST2). No TWIST2 code is included.
