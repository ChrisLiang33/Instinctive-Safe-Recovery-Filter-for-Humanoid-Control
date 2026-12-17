#!/bin/bash
# Solve, score and label one episode folder of start states.
#   bash planner/scripts/label_states.sh <episode folder> <plans folder>
# The episode folder comes from planner/python/snapshots_to_starts.py or tip_starts.py: starts_<tilt>.csv per chart, and meta.csv.
# Every state gets a first try from the standing robot's plan and, if that fails, a second one from the last good
# neighbour's plan. Writes labels.csv and results.txt.gz into the episode folder, and the plans to <plans folder>/<episode>.tar.gz.
# An episode takes minutes to hours. Episodes are independent, so run one job per folder on a cluster.
ep=$(realpath "${1:?an episode folder}"); plans=$(realpath -m "${2:?a folder for the plans}")
here=$(cd "$(dirname "$0")" && pwd); root=$(dirname "$here")
threads=${SLURM_CPUS_PER_TASK:-4}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
for starts in "$ep"/starts_*.csv; do
  [ -e "$starts" ] || continue
  tilt=$(basename "$starts" .csv); tilt=${tilt#starts_}
  mkdir -p "$work/$tilt"
  (
    export PLANNER_TILT=$tilt
    source "$root/env.sh"
    export G1_PAIR_MARGIN=0.02 G1_PAIR_MU=1e6 G1_END_POSE=300
    export G1_GUESS=$root/seeds/stand.csv G1_TWO_TRIES=1
    bash "$here/solve.sh" "$starts" 300 "$threads" "$work/$tilt/plan.csv" 2> "$work/$tilt/solve.err" > "$work/$tilt/solve.out"
  )
  echo "chart $tilt: $(grep -c '^RESULT' "$work/$tilt/solve.out") result lines for $(( $(wc -l < "$starts") - 1 )) states"
done
export PLANNER_TILT=0; source "$root/env.sh"
for d in "$work"/*/; do
  ls "$d"/plan_*.csv > /dev/null 2>&1 && python "$root/python/score.py" --csv "$d/scores.csv" "$d"/plan_*.csv > /dev/null
done
python "$root/python/gather_labels.py" "$ep" "$work"
cat "$work"/*/solve.out | grep -a '^RESULT' | sed -E 's/ trace=[^ ]*//' | gzip > "$ep/results.txt.gz"
mkdir -p "$plans" && tar -C "$work" -czf "$plans/$(basename "$ep").tar.gz" --exclude='solve.err' . && echo "plans: $plans/$(basename "$ep").tar.gz"
