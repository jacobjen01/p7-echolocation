# Training on AAU AI-LAB

AI-LAB: 11 nodes with 8 NVIDIA L4 GPUs each, Slurm + Singularity. Per job: at most 4 GPUs, 15 CPUs and 24 GB RAM
per GPU, 12 hours. Per user: 8 GPUs. Docs: https://hpc.aau.dk/ai-lab/

## 1. Get the code there (once)

```bash
ssh <you>@student.aau.dk@ailab-fe01.srv.aau.dk
git clone https://github.com/jacobjen01/p7-echolocation.git
cd p7-echolocation && git checkout machine-learning
bash machine_learning/ailab/setup.sh     #pip packages into ~/.local, then checks torch sees a GPU
```

## 2. Get the data there

Send the processed files (step 2 output), not the raw bags: about 64 kB per ping, about 38 MB per minute of
recording, roughly 10 times smaller than the bags. Make them at home with several cores:

```powershell
python 2_make_dataset.py --workers 8
```

Then copy `<ECHO_DATA_DIR>/processed/<version>/` to `~/echo_data/processed/<version>/` on AI-LAB, with WinSCP
(Synchronize, continues where it stopped) or `scp -r`. Use ailab-fe02 if fe01 is slow.
The images are stored uncompressed on purpose (training reads them straight from disk), so zipping saves little.

## 3. Train

```bash
cd ~/p7-echolocation/machine_learning
sbatch ailab/train.sh --quick            #check: 4 GPUs, 2 short epochs
sbatch ailab/train.sh --epochs 60        #real run; squeue --me shows it, tail -f echo_train_<id>.out follows it
sbatch ailab/train.sh --epochs 60 --resume runs/<run>   #after the 12 h limit
```

Copy `runs/<run>/` home to evaluate and plot, or run `sbatch ailab/run.sh 4_evaluate.py runs/<run> --locations ...`
(the top view also needs the session files).

## Notes

- Same code as at home: without torchrun it trains on one GPU or the CPU as before.
- 4 GPUs: each takes 32 pings per step, so one update sees 128. Fewer updates per epoch than at home: compare
  runs by epochs to the same score, not by epoch number.
- Containers: `ls /ceph/container/pytorch/`. Pick another with `SIF=/ceph/container/pytorch/<file>.sif sbatch ...`.
