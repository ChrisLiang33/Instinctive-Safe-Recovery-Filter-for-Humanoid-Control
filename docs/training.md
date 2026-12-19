# Training guide

This page gives every stage of the pipeline, with the settings of the models in the paper. Read it next to the docstring at the top of each
script, which explains the inputs and outputs in detail.

## Before you start: what "reproduce" means here

The released models were not trained in one pass. They came out of a chain of fine-tuning runs, where the backup policy, the safety map and the
tracker were each improved in turn against the others. Two things follow:

- **One fresh pass through this page will not give exactly our numbers.** When we retrained the last tracker stage straight from the base tracker,
  it came out more timid: it squatted less deeply and caught fewer falls. The chain matters.
- **The first tracker rounds used an early safety map** trained on labels from the planner instead of from the backup policy. That early map is not part of this
  repository. [The chain we ran](#the-chain-we-ran) marks those rounds.

The short recipe below is the pipeline as we would run it today. The section after it lists what we really ran.

**Hardware.** We trained on one NVIDIA RTX 5090 (32 GB) with 4,096 robots in parallel. Distillation took about half an hour.

**Conventions**
- h < 0 is safe, h > 0 is unsafe. This is the opposite of the paper's sign: the code's h is minus the paper's h.
- `runs/<name>/` in the current folder holds each training run. RSL-RL writes `model_<iteration>.pt` there. A fine-tuning run keeps counting
  iterations from the run that it starts from.
- `base.pt`, `tracker.pt`, `backup.pt` and `map.pt` below stand for the paths of the checkpoints that you picked. Leave checkpoints in their run folder: the scripts
  read `filter.json` next to them to tell a backup policy from a tracker.
- On the first pass there is no barrier-trained tracker yet. Use the base tracker wherever `tracker.pt` is asked for.

## The short recipe

### 0. Data

```bash
bash scripts/fetch_clips.sh
bash scripts/convert_clips.sh
python -m safe_recovery.safety_map.blank_map data/blank_map.pt
```

This gives `data/all_clips.npz`: 40 clips on the ball-hand robot at 50 frames per second. The blank map lets the first stages run before a real map exists.

### 1. Base tracker

```bash
python -m safe_recovery.tracker.train_base data/all_clips.npz --run base --iterations 20000
```

### 2. Backup policy

**Stage A, falls from the clips.** It starts from a tracker, so it already knows how to balance.

```bash
python -m safe_recovery.backup.train data/all_clips.npz --map data/blank_map.pt --init runs/base/model_19999.pt --run backup_a --iterations 10000
```

**Stage B, with hints from the planner.** `plan_starts.npz` holds start states with the joint angles of a planned catch. See [Plan starts](#plan-starts).

```bash
python -m safe_recovery.backup.train data/all_clips.npz --map data/blank_map.pt --init runs/backup_a/model_9999.pt --run backup_b --iterations 10000 \
    --step-starts data/plan_starts.npz --plan-share 0.6 --step-share 0.5 --std 0.3
```

**Stage C, tips in every direction, delay, and gentler on the motors.**

```bash
python planner/python/tip_starts_training.py data/tips.csv data/tips_meta.csv
python -m safe_recovery.safety_map.label tips data/all_clips.npz data/tips.csv --labels data/tips_meta.csv --map data/blank_map.pt --out data/tips_pool.npz
python -m safe_recovery.backup.tip_starts build data/all_clips.npz data/tips_pool.npz data/tips_meta.csv --map data/blank_map.pt --out data/tip_bank.npz
python -m safe_recovery.backup.train data/all_clips.npz --map data/blank_map.pt --init runs/backup_b/model_9999.pt --run backup_c --iterations 10000 \
    --step-starts data/plan_starts.npz --tip-bank data/tip_bank.npz --std 0.3
```

**Stage D, real hand-overs.** This stage needs a first safety map (stage 3) and a tracker. It records robots at the moment the switch hands over, then trains
on those states.

```bash
python -m safe_recovery.backup.handover_starts data/all_clips.npz --maps map.pt --tracker tracker.pt --backup runs/backup_c/model_9999.pt --out data/handover.npz
python -m safe_recovery.backup.train data/all_clips.npz --map data/blank_map.pt --init runs/backup_c/model_9999.pt --run backup_d --iterations 5000 \
    --step-starts data/plan_starts.npz --tip-bank data/tip_bank.npz --handover data/handover.npz --hand-share 0.5 --early 0.4:0.5
```

**Stage E, softer hands and left-right symmetry.**

```bash
python -m safe_recovery.backup.train data/all_clips.npz --map data/blank_map.pt --init runs/backup_d/model_4999.pt --run backup_e --iterations 6000 \
    --step-starts data/plan_starts.npz --tip-bank data/tip_bank.npz --handover data/handover.npz --hand-share 0.5 --early 0.4:0.5 \
    --hand-brake 5 --hand-brake-v0 2.0 --touch-charge 12 --mirror-starts --symmetry-aug
python -m safe_recovery.backup.train data/all_clips.npz --map data/blank_map.pt --init runs/backup_e/model_5999.pt --run backup_f --iterations 4000 \
    --step-starts data/plan_starts.npz --tip-bank data/tip_bank.npz --handover data/handover.npz --hand-share 0.5 --early 0.4:0.5 \
    --hand-brake 5 --hand-brake-v0 2.0 --touch-charge 12 --mirror-starts --symmetry-aug --symmetry 0.5
```

#### Rewards of the backup policy

| Term | Weight | From stage |
|---|---|---|
| `stance_rest`: in the three-point stance and at rest | 1.0, then 2.5 from stage B | A |
| `stance_contact`: the three contacts are down | 1.5 | A only |
| `plan_hint`: follow the plan's joint angles | 1.0 | B |
| `action_rate_l2` | -0.2 | A |
| `joint_limit` | -10 | A |
| `self_collisions` | -10 | A |
| `joint_vel` | -0.002 | C |
| `torque_peak`: motor torque near its peak | -10 | C |
| `impact`: hard landings | -2 | C |
| `hold_drift`: creeping once the stance is held | -2 | C |
| hand brake: a ball hand coming down too fast | `--hand-brake 5` | E |
| touch charge: a run that ends on a forbidden contact | `--touch-charge 12` | E |

The exact formulas are in `safe_recovery/backup/stance_env.py`, `plan_starts.py` and `env.py`. A run ends on time-out or on a forbidden floor contact. The policy
reads the gyro, joint angles, joint speeds, its last action and the gravity direction.

### 3. Safety map

**Collect states.** The source names matter: `base`, anything that starts with `tracker`, and anything that starts with `backup`.

```bash
L="python -m safe_recovery.safety_map.label"
$L collect data/all_clips.npz --map data/blank_map.pt --out data/pool.npz --source base=base.pt --source tracker=tracker.pt --source backup=backup.pt
$L collect data/all_clips.npz --map data/blank_map.pt --out data/pool_low.npz --low --seconds 4 --every 2 --seed 31 \
    --source base_low=base.pt --source tracker_low=tracker.pt --source backup_low=backup.pt
$L collect data/all_clips.npz --map data/blank_map.pt --out data/pool_lag.npz --seed 41 --lag-ms 0:30 --source tracker_lag=tracker.pt
$L collect data/all_clips.npz --map data/blank_map.pt --out data/pool_low_lag.npz --low --seconds 4 --every 2 --seed 42 --lag-ms 0:30 \
    --source tracker_lag_low=tracker.pt
```

**Label them.** From each state the tracker drives for 0.16 s, then the backup policy for 4 s, with 0 to 30 ms of delay.

```bash
CBVF="--lookahead 0.16 --lag-ms 0:30 --cbvf 1.5 --cbvf-cap 0.05 --cbvf-body-cap 0.2"
$L lookahead data/all_clips.npz data/pool.npz data/pool_low.npz data/pool_lag.npz data/pool_low_lag.npz --map data/blank_map.pt \
    --policy backup.pt --tracker tracker.pt --out data/labels.npz --pick 200000 --seed 7 $CBVF
$L lookahead data/all_clips.npz data/tips_pool.npz --all --robots 1454 --map data/blank_map.pt --policy backup.pt --tracker tracker.pt --out data/tips_labels.npz $CBVF
```

**Turn the labels into CBVF targets, add the tips, and train three seeds.**

```bash
python -m safe_recovery.safety_map.cbvf_targets data/labels.npz data/labels
python -m safe_recovery.safety_map.cbvf_targets data/tips_labels.npz data/tips_labels
python -m safe_recovery.safety_map.add_tips data/labels_cbvf_body15.npz data/tips_labels_cbvf_body15.npz data/tips_meta.csv data/map_set.npz
for seed in 0 1 2; do
  python -m safe_recovery.safety_map.train data/map_set.npz runs/map/seed$seed --epochs 300 --margin 0 --sign 1 --floor-clamp 10 \
      --stop-on size --seed $seed --split-seed 0
done
```

Keep the seed with the lowest `stop-set loss`, the last line of its output. Then look at `safety_map/check.py`, which reports the errors that matter: states called safe
that the backup policy does not catch, and ordinary squats called unsafe. `safety_map/pick_band.py` carries a blend start over from an older map to a new one.

### 4. Tracker with barrier rewards

```bash
python -m safe_recovery.tracker.train data/all_clips.npz --map map.pt --init base.pt --run tracker --iterations 10000 \
    --floor-end --backup --switch backup.pt --switch-hold --blend-from -0.0722 --driver-pay \
    --margin-weight 0.25 --margin-from -0.0887 --gamma 0.029554 --lag
```

- `--switch ... --switch-hold` puts the hand-over in the training loop, latched for good.
- `--driver-pay` pays the tracker only while it is the one driving. Without it, the tracker learns to fall early and collect the backup policy's reward.
- `--gamma` is the decay per step that the barrier allows: 1 - exp(-1.5 x 0.02).
- `--lag` trains with 0 to 30 ms of delay.

`pick_band.py` gave the blend start -0.0722 and the margin start -0.0887 for our map. Yours will differ. The released filter runs with a later blend start, -0.03, which made almost no
difference in catches and interferes less.

Stages 2D, 3 and 4 depend on each other. Go around the loop again with the better tracker and backup policy.

### 5. Student

```bash
python -m safe_recovery.student.train data/all_clips.npz --map map.pt --driver tracker.pt --backup backup.pt --blend -0.03 \
    --robots 4096 --iters 2000 --out runs/student
```

### 6. Test and export

```bash
MAP=map.pt BASE=base.pt HANDOVER=data/handover.npz bash scripts/evaluate.sh student:runs/student/student_2000.pt student
MAP=map.pt BASE=base.pt HANDOVER=data/handover.npz bash scripts/evaluate.sh 'switch:tracker.pt+backup.pt@-0.03:0!hold' teacher
python -m safe_recovery.evaluation.summarize student=results/student teacher=results/teacher

mkdir -p release && cp safe_recovery/student/runtime.py release/
python -m safe_recovery.student.export release --student runs/student/student_2000.pt --motion data/all_clips.npz --map map.pt --latch-h 0.0 --latch-ticks 1
python -m safe_recovery.student.export_onnx release release/onnx runs/student/student_2000.pt
```

## Plan starts

The planner solves for a catch from a given start state. The backup policy then gets some of those start states in training, with the plan's joint angles as a hint. You can
skip this stage: leave out `--step-starts` and train longer, but then stages C to E do not apply, since `--tip-bank` needs `--step-starts`.

1. Build the planner: [planner/README.md](../planner/README.md).
2. Make start states: `planner/python/tip_starts.py` for tipping robots, and `planner/python/hard_states.py` then `snapshots_to_starts.py` for states that
   two earlier backup policies both failed to catch.
3. Solve and score them, one job per episode folder: `planner/scripts/label_states.sh`.
4. Gather: `planner/python/gather_run.py`, then `planner/python/plan_hints.py`.
5. Build the file for training: `python -m safe_recovery.backup.plan_bank` (see its docstring for the three steps).

`hard_states.py` asks for a snapshots file, from which it reads only the joint names and the time step. This makes one:

```bash
python -c "import csv, numpy as np; np.savez('data/robot.npz', joint_names=[r['joint'] for r in csv.DictReader(open('deploy/joints.csv'))], step_dt=0.02)"
```

## The chain we ran

For the record, these are the runs behind the paper's models. All used 4,096 robots and seed 1.

**Base tracker:** 20,000 iterations.

**Tracker.** "Start" is the run it was fine-tuned from.

| Run | Start | Iterations | Safety map | Settings beyond the defaults |
|---|---|---|---|---|
| 1 to 4 | base, then the run before | 5,000 each | early maps, planner labels | none |
| 5 | 4 | 10,000 | early map, planner labels | `--floor-end` |
| 6 | 5 | 10,000 | backup labels | `--floor-end --backup` |
| 7 | 6 | 10,000 | backup labels | `--floor-end --backup --blend-from -0.025 --guide <backup> --guide-weight 2.0 --guide-sigma2 1.0` |
| 8 | 7 | 10,000 | backup labels, 0.35 s look-ahead | `--floor-end --backup --blend-from -0.025 --switch <backup> --switch-hold --driver-pay --margin-weight 0.5 --margin-from -0.045` |
| 9, released | 8 | 10,000 | the released map | `--floor-end --backup --blend-from -0.0722 --switch <released backup> --switch-hold --driver-pay --margin-weight 0.25 --margin-from -0.0887 --gamma 0.029554 --lag` |

The defaults are `--w-value 1 --w-decay 1 --h-scale 0.5 --gamma 0.05 --d-max 0.05`.

**Backup policy**

| Run | Start | Iterations | Settings |
|---|---|---|---|
| 1 | tracker 5 | 10,000 | stage A |
| 2 | 1 | 10,000 | stage B with an earlier set of plans, `--plan-share 0.5` |
| 3 | 2 | 10,000 | stage B |
| 4 | 3 | 10,000 | stage C |
| 5 | 4 | 5,000 | stage D |
| 6 | 5 | 6,000 | stage E, first command |
| 7, released | 6 | 4,000 | stage E, second command |

**Safety map:** 136,073 labelled states and 1,454 tips, labelled with the released backup policy and tracker run 8. The pools came from the base tracker, tracker runs 6 and 8, and backup runs 1 and 3.

**Student:** 2,000 iterations, 31 minutes, from tracker run 9, the released map and the released backup policy.

## Optional studies in this repository

- `safe_recovery/student/harvest.py` and `supervised_h.py`: an estimate of h from sensors alone, trained on recorded teacher runs without DAgger. It calls the hand-over too late once
  it drives, which is why the student is trained with DAgger.
- `safe_recovery/student/h_in_sim.py`: that estimate in the loop.
- `safe_recovery/evaluation/lunge_push.py`: pushes against a held lunge.
- `safe_recovery/evaluation/boundary_approach.py`: how fast h rises as the tracker nears the boundary.
