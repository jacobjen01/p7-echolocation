#!/usr/bin/env bash
# Record a 60 s rosbag named standing_still_<room>_<n>, where n auto-increments.
# Usage: ./record_bag.sh <room_nr> [duration_seconds]

set -euo pipefail

# ---- Config -------------------------------------------------------------
TOPICS=(
  /scan
  /camera/camera/imu
  /recordings
  /chirp_emitted
  /temperature
  /humidity
)
OUTPUT_DIR="~/p7-echolocation/rosbags/"          # where bags are stored
PREFIX="standing_still"
# -------------------------------------------------------------------------

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <room_nr> [duration_seconds]"
  exit 1
fi

ROOM="$1"
DURATION="${2:-60}"

# Find the next free recording number for this room
n=1
while [[ -e "${OUTPUT_DIR}/${PREFIX}_${ROOM}_${n}" ]]; do
  ((n++))
done

BAG_NAME="${OUTPUT_DIR}/${PREFIX}_${ROOM}_${n}"

echo "Recording ${DURATION}s to: ${BAG_NAME}"
echo "Topics: ${TOPICS[*]}"

# SIGINT lets rosbag2 close the bag cleanly; timeout exits 124 on expiry
timeout -s INT "${DURATION}" ros2 bag record -o "${BAG_NAME}" "${TOPICS[@]}" || {
  code=$?
  [[ $code -eq 124 ]] || { echo "Recording failed (exit $code)"; exit $code; }
}

echo "Done. Saved ${BAG_NAME}"
ros2 bag info "${BAG_NAME}"
