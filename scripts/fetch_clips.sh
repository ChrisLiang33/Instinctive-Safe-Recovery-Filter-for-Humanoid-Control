#!/bin/bash
# Download the 40 G1 motion clips this project trains on (90 MB): the LAFAN1 motions that Unitree retargeted to the G1.
#   bash scripts/fetch_clips.sh
# Source: https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset (folder g1/). Check the licences there first: the
# motion capture underneath is Ubisoft's LAFAN1, CC BY-NC-ND 4.0.
# Each file: root position (3), root quaternion x y z w (4) and 29 joint angles per frame, at 30 frames per second.
set -e
source "$(dirname "$0")/common.sh"
mkdir -p "$DATA/clips"
tail -n +2 "$REPO/safe_recovery/robot/clips_manifest.csv" | while IFS=, read -r clip group bytes rest; do
  f=$DATA/clips/$clip.csv
  if [ -f "$f" ] && [ "$(wc -c < "$f")" -eq "$bytes" ]; then continue; fi
  curl -sSL --fail -o "$f" "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/$clip.csv"
  got=$(wc -c < "$f")
  [ "$got" -eq "$bytes" ] || echo "$clip: $got bytes, expected $bytes"
done
echo "$(ls "$DATA"/clips/*.csv | wc -l) clips in $DATA/clips"
