#!/usr/bin/env bash
# Record a rosbag named <prefix>_<room>_<n>, where n auto-increments. Run it inside the container.
# Usage: ./record_bag.sh <room_nr> [duration_seconds] [prefix]
#   ./record_bag.sh 3              -> rosbags/standing_still_3_<n>, 60 s
#   ./record_bag.sh 3 120 moving   -> rosbags/moving_3_<n>, 120 s
# Bags go to rosbags/ in this repo (git-ignored), wherever the repo is.

set -euo pipefail

# ---- Config -------------------------------------------------------------
TOPICS=(
  /recordings          # the 7 microphones
  /chirp_emitted
  /scan                # LiDAR = ground truth
  /tf_static           # robot model: where the LiDAR sits relative to the mic array (step 1 needs it)
  /tf                  # odom -> body while moving
  /odom                # robot motion (Spot odometry)
  /temperature         # speed of sound
  /humidity
  /camera/camera/imu
)
OUTPUT_DIR="$(cd "$(dirname "$0")/.." && pwd)/rosbags"
# -------------------------------------------------------------------------

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <room_nr> [duration_seconds] [prefix]"
  exit 1
fi

ROOM="$1"
DURATION="${2:-60}"
PREFIX="${3:-standing_still}"
mkdir -p "${OUTPUT_DIR}"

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
