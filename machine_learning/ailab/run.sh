#!/bin/bash
#Any step on 1 GPU and 15 CPUs (AI-LAB hands out CPUs per GPU). From machine_learning/:
#  sbatch ailab/run.sh 2_make_dataset.py --workers 14 --skip-done
#  sbatch ailab/run.sh 1_convert_bags.py $ECHO_DATA_DIR/raw_bags/standing_still_1_* --location A1_1
#  sbatch ailab/run.sh 4_evaluate.py runs/<run> --locations A1_4
#Output in <job name>_<job id>.out. Data in ECHO_DATA_DIR (default ~/echo_data).
#SBATCH --job-name=echo_step
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
SIF=${SIF:-/ceph/container/pytorch/pytorch_25.04.sif}
export ECHO_DATA_DIR=${ECHO_DATA_DIR:-$HOME/echo_data}
srun singularity exec --nv "$SIF" python "$@"
