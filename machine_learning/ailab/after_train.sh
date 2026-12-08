#!/bin/bash
#Evaluate and export a finished training job. Queue it behind the training job, from machine_learning/:
#  t=$(sbatch --parsable --job-name=near32 ailab/train.sh --epochs 60)
#  sbatch --dependency=afterok:$t ailab/after_train.sh near32_$t.out
#Needs the same ECHO_* settings as the training job (sbatch passes the environment on).
#SBATCH --job-name=echo_after
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
SIF=${SIF:-/ceph/container/pytorch/pytorch_26.10.sif}
export ECHO_DATA_DIR=${ECHO_DATA_DIR:-$HOME/echo_data}
run=runs/$(grep "Run folder" $1 | head -1 | sed "s/.*runs\///")
echo "run $run"
for l in hallway cluttered_room walk_11; do
    srun singularity exec --nv "$SIF" python 4_evaluate.py $run --locations $l
done
srun singularity exec --nv "$SIF" python 5_export.py $run
