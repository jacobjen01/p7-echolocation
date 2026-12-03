#!/bin/bash
#GIGA run, detached on the AI-LAB front-end. Log: ~/giga_chain.log
cd ~/p7-echolocation/machine_learning
log() { echo "$(date '+%m-%d %H:%M') $*"; }
while pgrep -u $USER -x rclone >/dev/null; do sleep 60; done
log "download done: $(tail -1 ~/echo_data/download_30_11.log)"
D=$HOME/echo_data/raw_bags/data_30_11_2026

#1) chirp gate, 2) step 1 on GOOD bags (glass dropped), 3) step 2 with 2 augmented copies of training sessions
P=$(ECHO_DATA_DIR=$HOME/echo_data sbatch --parsable --job-name=giga_prepare --gres=gpu:2 --cpus-per-task=30 --mem=48G \
    --time=12:00:00 --output=%x_%j.out --wrap "S=/ceph/container/pytorch/pytorch_26.10.sif
ls -d $D/continuous_*/ | xargs -P 4 -I{} singularity exec \$S python giga_check.py {} > giga_check.txt
cat giga_check.txt
grep ^GOOD giga_check.txt | awk '{print \$2}' | while read b; do n=\$(basename \$b | cut -d_ -f2); echo \"\$b walk_\$n\"; done > giga_good.txt
cat giga_good.txt | xargs -P 4 -L 1 sh -c 'singularity exec /ceph/container/pytorch/pytorch_26.10.sif python 1_convert_bags.py \$0 --location \$1'
singularity exec \$S python 2_make_dataset.py --workers 28 --augment 2 --skip-done")
log "prepare job $P"

train() {  #$1 = channels. Train, resume after the 12 h limit, then evaluate on every test area.
    local ch=$1 job run state
    job=$(ECHO_BASE_CHANNELS=$ch sbatch --parsable --dependency=afterok:$P --job-name=giga$ch ailab/train.sh --epochs 60)
    log "giga$ch train job $job"
    while true; do
        while squeue -h -j $job | grep -q .; do sleep 120; done
        state=$(sacct -j $job -X -n -o State | head -1 | tr -d ' ')
        run=runs/$(grep "Run folder" giga${ch}_$job.out | head -1 | sed "s/.*runs\///")
        log "giga$ch job $job ended: $state, $run"
        [ "$state" = TIMEOUT ] || break
        job=$(ECHO_BASE_CHANNELS=$ch sbatch --parsable --job-name=giga$ch ailab/train.sh --epochs 60 --resume $run)
        log "giga$ch resumed as job $job"
    done
    [ "$state" = COMPLETED ] || { log "giga$ch FAILED ($state), no evaluation"; return; }
    for l in hallway cluttered_room walk_11; do
        log "giga$ch eval $l job $(sbatch --parsable --job-name=giga${ch}_eval_$l ailab/run.sh 4_evaluate.py $run --locations $l)"
    done
}
train 64 &
train 32 &
wait
log "chain finished"
