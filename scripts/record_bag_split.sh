#!/usr/bin/env bash
# Record continuously into one bag named continuous_<room>_<n> (n auto-increments),
# split into a new .mcap file every SPLIT_SECONDS. Runs until Ctrl+C.
# Usage: ./record_bag_split.sh <room_nr> [split_seconds]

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
  /spot/camera/back_fisheye_image/compressed
  /spot/camera/frontleft_fisheye_image/compressed
  /spot/camera/frontright_fisheye_image/compressed
  /spot/camera/left_fisheye_image/compressed
  /spot/camera/right_fisheye_image/compressed
  /odom
)
# Bags go next to this script, whoever runs it.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/data_collection_run_building_A1/"
# -------------------------------------------------------------------------

usage() {
  echo "Usage: $0 <room_nr> [split_seconds]"
  echo "  e.g. $0 4      -> continuous_4_<n>/, new file every 60 s"
  echo "       $0 4 30   -> continuous_4_<n>/, new file every 30 s"
  exit 1
}

[[ $# -lt 1 ]] && usage

PREFIX="continuous"
ROOM="$1"
SPLIT_SECONDS="${2:-60}"

mkdir -p "${OUTPUT_DIR}"

# Find the next free recording number for this room
n=1
while [[ -e "${OUTPUT_DIR}/${PREFIX}_${ROOM}_${n}" ]]; do
  ((n++))
done

BAG_NAME="${OUTPUT_DIR}/${PREFIX}_${ROOM}_${n}"

echo "Recording continuously to: ${BAG_NAME}"
echo "Splitting every ${SPLIT_SECONDS}s (files: $(basename "${BAG_NAME}")_0.mcap, _1.mcap, ...)"
echo "Topics: ${TOPICS[*]}"
echo "Press Ctrl+C to stop (the current file is closed cleanly)"

# Let Ctrl+C reach the recorder but not kill this script, so the summary below still runs.
trap ':' INT

# rosbag2 handles the splitting itself via --max-bag-duration.
code=0
ros2 bag record -o "${BAG_NAME}" \
  --max-bag-duration "${SPLIT_SECONDS}" \
  --topics "${TOPICS[@]}" || code=$?

# 130 = stopped with Ctrl+C, which is the normal way to end
if [[ $code -ne 0 && $code -ne 130 ]]; then
  echo "Recording failed (exit $code)"
  exit $code
fi

echo "Done. Saved ${BAG_NAME}"
ls -1 "${BAG_NAME}"
ros2 bag info "${BAG_NAME}"
