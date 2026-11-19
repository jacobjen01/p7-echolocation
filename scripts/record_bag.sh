#!/usr/bin/env bash
# Record a rosbag named <mode>_<room>_<n>, where n auto-increments.
# Usage: ./record_bag.sh <standing|moving> <room_nr> [duration_seconds]

set -euo pipefail

# ---- Config -------------------------------------------------------------
TOPICS=(
  /scan
  /camera/camera/imu
  /recordings
  /chirp_emitted
  /camera/camera/accel/imu_info
  /camera/camera/accel/metadata
  /camera/camera/accel/sample
  /camera/camera/gyro/imu_info
  /camera/camera/gyro/metadata
  /camera/camera/gyro/sample
  /parameter_events
  /rosout
  /tf_static
  /tf
  /temperature
  /humidity
  /joint_states
  /p7_robot_description
  /temperature
  /humidity
)
# Bags go in a "rosbags" folder next to this script, whoever runs it.
# (Don't use "~" inside quotes: bash won't expand it.)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/data_collection_run_building_A1/"
# -------------------------------------------------------------------------

usage() {
  echo "Usage: $0 <standing|moving> <room_nr> [duration_seconds]"
  echo "  e.g. $0 standing 4      -> standing_still_4_<n>"
  echo "       $0 moving 4 90     -> moving_4_<n>, 90 s"
  exit 1
}

[[ $# -lt 2 ]] && usage

case "$1" in
  standing|standing_still|s) PREFIX="standing_still" ;;
  moving|m)                  PREFIX="moving" ;;
  *) echo "Unknown mode: '$1'"; usage ;;
esac

ROOM="$2"
DURATION="${3:-62}"

mkdir -p "${OUTPUT_DIR}"

# Find the next free recording number for this mode + room
n=1
while [[ -e "${OUTPUT_DIR}/${PREFIX}_${ROOM}_${n}" ]]; do
  ((n++))
done

BAG_NAME="${OUTPUT_DIR}/${PREFIX}_${ROOM}_${n}"

echo "Recording ${DURATION}s to: ${BAG_NAME}"
echo "Topics: ${TOPICS[*]}"
echo "(Ctrl+C stops early and still saves the bag)"

# --foreground keeps the recorder attached to the terminal so Ctrl+C reaches it.
# SIGINT lets rosbag2 close the bag cleanly; timeout exits 124 on expiry.
code=0
timeout --foreground -s INT "${DURATION}" \
  ros2 bag record -o "${BAG_NAME}" --topics "${TOPICS[@]}" || code=$?

# 124 = time's up, 130 = stopped with Ctrl+C; both are normal endings
if [[ $code -ne 0 && $code -ne 124 && $code -ne 130 ]]; then
  echo "Recording failed (exit $code)"
  exit $code
fi

echo "Done. Saved ${BAG_NAME}"
ros2 bag info "${BAG_NAME}"
