#!/bin/bash
# Turn the clips into motions of the ball-hand robot at 50 frames per second, and join them into one file.
#   bash scripts/convert_clips.sh         (needs a GPU; writes $DATA/motions/<clip>.npz and $DATA/all_clips.npz)
set -e
source "$(dirname "$0")/common.sh"
mkdir -p "$DATA/motions"
for csv in "$DATA"/clips/*.csv; do
  clip=$(basename "$csv" .csv)
  [ -f "$DATA/motions/$clip.npz" ] && continue
  $PYTHON -m safe_recovery.robot.convert_motion --robot g1_ball --input-file "$csv" --output-name "$DATA/motions/$clip.npz" \
      --input-fps 30 --output-fps 50 > "$DATA/motions/$clip.log" 2>&1 && echo "converted $clip" || echo "FAILED $clip, see $DATA/motions/$clip.log"
done
$PYTHON -m safe_recovery.robot.motions "$DATA/all_clips.npz" "$DATA"/motions/*.npz
