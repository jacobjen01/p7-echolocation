#!/bin/bash
#Step 3 on 4 GPUs, the AI-LAB maximum per job (8 per user: a second job can train another setting meanwhile).
#From machine_learning/:
#  sbatch ailab/train.sh --quick                              #first: check that 4 GPUs work together
#  sbatch ailab/train.sh --epochs 60
#  sbatch ailab/train.sh --epochs 60 --resume runs/<run>      #continue after the 12 h limit, same --epochs
#Output in echo_train_<job id>.out, the run itself in runs/<timestamp>/.
#SBATCH --job-name=echo_train
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=60
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
SIF=${SIF:-/ceph/container/pytorch/pytorch_26.10.sif}
export ECHO_DATA_DIR=${ECHO_DATA_DIR:-$HOME/echo_data}
srun singularity exec --nv "$SIF" python -m torch.distributed.run --standalone --nproc_per_node=4 3_train.py "$@"
