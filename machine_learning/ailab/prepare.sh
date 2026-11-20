#!/bin/bash
#Zips from Teams -> processed files, all on AI-LAB. From machine_learning/: sbatch ailab/prepare.sh
#Zips in ~/echo_data/zips (rclone copy teams:DATA ...). Add new zips and their locations below.
#SBATCH --job-name=echo_prepare
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
set -e
SIF=${SIF:-/ceph/container/pytorch/pytorch_26.10.sif}
export ECHO_DATA_DIR=${ECHO_DATA_DIR:-$HOME/echo_data}
py() { singularity exec "$SIF" python "$@"; }
RAW=$ECHO_DATA_DIR/raw_bags

for z in "$ECHO_DATA_DIR"/zips/*.zip; do
    out=$RAW/$(basename "$z" .zip)
    [ -d "$out" ] || py -m zipfile -e "$z" "$out"
done
A1=$RAW/data_collection_run_building_A1/data_collection_run_building_A1
MY=$RAW/my_bags
NEW=$RAW/rosbags_2026-11-19/rosbags_2026-11-19

#Step 1, one process per location
for s in 1 2 3 4; do py 1_convert_bags.py $A1/standing_still_${s}_* --location A1_$s & done
py 1_convert_bags.py $MY/standing_still_with*obstecle_* $MY/standing_still_10_1 --location obstacle_room &
py 1_convert_bags.py $MY/standing_still_movement_* --location movement &
py 1_convert_bags.py $MY/standing_still_clutteredRoom_* --location cluttered_room &
for s in 1 2 3; do py 1_convert_bags.py $NEW/*_clean*obj_${s}* --location clean_$s & done
py 1_convert_bags.py $NEW/moving_hallway_* --location hallway &
wait

py 2_make_dataset.py --workers 14 --skip-done
