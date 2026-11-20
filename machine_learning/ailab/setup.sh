#!/bin/bash
#One-time setup on AI-LAB: the Python packages the PyTorch container lacks, installed into ~/.local
#(home is mounted inside the container, so every later job sees them).
#Run on the front-end, from the repo root: bash machine_learning/ailab/setup.sh
#ls /ceph/container/pytorch/ shows the containers; set SIF to pick another one.
set -e
SIF=${SIF:-/ceph/container/pytorch/pytorch_26.10.sif}
srun --time=00:30:00 --mem=8G --cpus-per-task=2 \
    singularity exec "$SIF" pip install --user h5py rosbags matplotlib pytest -e echo_core
srun --time=00:10:00 --mem=8G --cpus-per-task=2 --gres=gpu:1 \
    singularity exec --nv "$SIF" python -c "import torch, h5py, rosbags, echo_core; print('torch', torch.__version__, 'GPU', torch.cuda.is_available())"
