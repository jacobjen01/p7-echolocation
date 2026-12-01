#!/bin/bash
#Follow-up run with walk_14 in validation. $1 = channels. Train, resume after the 12 h limit, evaluate, export ONNX.
ch=$1
cd ~/p7-echolocation/machine_learning
log() { echo "$(date '+%m-%d %H:%M') $*"; }
job=$(ECHO_BASE_CHANNELS=$ch sbatch --parsable --job-name=walkval$ch ailab/train.sh --epochs 60)
log "walkval$ch train job $job"
while true; do
    while squeue -h -j $job | grep -q .; do sleep 120; done
    state=$(sacct -j $job -X -n -o State | head -1 | tr -d ' ')
    run=runs/$(grep "Run folder" walkval${ch}_$job.out | head -1 | sed "s/.*runs\///")
    log "walkval$ch job $job ended: $state, $run"
    [ "$state" = TIMEOUT ] || break
    job=$(ECHO_BASE_CHANNELS=$ch sbatch --parsable --job-name=walkval$ch ailab/train.sh --epochs 60 --resume $run)
    log "walkval$ch resumed as job $job"
done
[ "$state" = COMPLETED ] || { log "walkval$ch FAILED ($state)"; exit; }
for l in hallway cluttered_room walk_11; do
    log "walkval$ch eval $l job $(sbatch --parsable --job-name=walkval${ch}_eval_$l ailab/run.sh 4_evaluate.py $run --locations $l)"
done
log "walkval$ch export job $(sbatch --parsable --job-name=walkval${ch}_export ailab/run.sh 5_export.py $run)"
