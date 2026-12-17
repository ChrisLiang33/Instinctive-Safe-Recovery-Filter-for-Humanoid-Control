#!/bin/bash
# The simulation tests of one controller: clips, mid-stride pushes, hard commands and the stress test.
#   bash scripts/evaluate.sh <controller> <name>
# <controller> is one of
#   student:<student.pt>                                         the distilled network
#   "switch:<tracker.pt>+<backup.pt>@-0.03:0!hold"               the filter it was distilled from
# Needs MAP=<safety map> and BASE=<base tracker>, and HANDOVER=<handover starts> for the strict push set. Writes
# results/<name>/; then
#   python -m safe_recovery.evaluation.summarize <name>=results/<name>
set -e
source "$(dirname "$0")/common.sh"
spec=${1:?a controller}; name=${2:?a name}
: "${MAP:?the safety map the controller was trained with}" "${BASE:?the base tracker, the first column of the clip table}"
motion=${MOTION:-$DATA/all_clips.npz}
out=${RESULTS:-results}/$name
mkdir -p "$out"

# clips: 1,024 robots on all clips, three seeds, without delay and with 30 ms of loop delay
for seed in 7 8 9; do
  for ms in 0 30; do
    [ -s "$out/clips_d${ms}_s$seed.log" ] || $PYTHON -m safe_recovery.evaluation.clips "$motion" --map "$MAP" --before "$BASE" --after "$spec" \
        --latency-ms $ms --mu 0.6 --seed $seed > "$out/clips_d${ms}_s$seed.log" 2>&1 || echo "FAILED clips $ms ms seed $seed"
  done
done

# pushes: 250 N for 0.2 s, mid-stride, from four directions
straight32="--avoid-test 24 --spacing 6 --kinds straight=32,turning=32"
for ms in 0 20 30; do
  for set in strict broad fresh3 fresh4; do
    case $set in
      strict) [ -n "$HANDOVER" ] || { echo "no HANDOVER file: strict push set skipped"; continue; }
              options="--seed 1 --avoid-test 24 --avoid-frames $HANDOVER:frame:1 --spacing 6 --kinds straight=12,turning=22 --hands" ;;
      broad)  options="--seed 2 $straight32 --hands" ;;
      fresh3) options="--seed 3 $straight32" ;;
      fresh4) options="--seed 4 $straight32" ;;
    esac
    [ -f "$out/push_${set}_d$ms.npz" ] || $PYTHON -m safe_recovery.evaluation.pushes "$motion" --map "$MAP" --out "$out/push_${set}_d$ms.npz" $options \
        --forces 250 --latency-ms $ms --mu 0.6 --name "$name" "$spec" > "$out/push_${set}_d$ms.log" 2>&1 || echo "FAILED pushes $set $ms ms"
  done
done

# hard commands: squats, lunges, jumps and commanded falls, three runs
for run in 0 1 2; do
  for ms in 0 30; do
    [ -f "$out/hard_d${ms}_r$run.npz" ] || $PYTHON -m safe_recovery.evaluation.hard_commands "$motion" --map "$MAP" --latency-ms $ms \
        --ctrl "$name=$spec" --out "$out/hard_d${ms}_r$run.npz" > "$out/hard_d${ms}_r$run.log" 2>&1 || echo "FAILED hard commands $ms ms run $run"
  done
done

# stress: the clips with friction, masses, motor strength, delay and pushes drawn at random
for seed in 7 8 9; do
  [ -s "$out/stress_s$seed.log" ] || $PYTHON -m safe_recovery.evaluation.clips "$motion" --map "$MAP" --before "$BASE" --after "$spec" --dr \
      --seed $seed > "$out/stress_s$seed.log" 2>&1 || echo "FAILED stress seed $seed"
done
$PYTHON -m safe_recovery.evaluation.summarize "$name=$out"
