#!/bin/bash
#One experiment: train (resume after the 12 h limit), evaluate on the test rooms. Settings come from ECHO_* variables,
#sbatch passes them on. EPOCHS and TIME (Slurm time limit) for short runs, e.g. before a maintenance window. From machine_learning/: ECHO_MOTION=1 nohup bash ailab/exp_chain.sh motion4 > motion4.chain 2>&1 &
name=$1
cd "$(dirname "$0")/.."
export PYTHONPATH=$(cd ..; pwd)  #this copy's echo_core before the pip -e one (setup.sh points that at ~/p7-echolocation)
log() { echo "$(date '+%m-%d %H:%M') $*"; }
log "$name: $(env | grep ^ECHO_ | tr '\n' ' ')"
job=$(sbatch --parsable --job-name=$name --time=${TIME:-12:00:00} ailab/train.sh --epochs ${EPOCHS:-60})
log "$name train job $job"
while true; do
    while squeue -h -j $job | grep -q .; do sleep 120; done
    state=$(sacct -j $job -X -n -o State | head -1 | tr -d ' ')
    run=runs/$(grep "Run folder" ${name}_$job.out | head -1 | sed "s/.*runs\///")
    log "$name job $job ended: $state, $run"
    [ "$state" = TIMEOUT ] || break
    job=$(sbatch --parsable --job-name=$name ailab/train.sh --epochs ${EPOCHS:-60} --resume $run)
    log "$name resumed as job $job"
done
[ "$state" = COMPLETED ] || { log "$name FAILED ($state)"; exit 1; }
for l in hallway cluttered_room walk_11; do  #in parallel
    e=$(sbatch --parsable --job-name=${name}_eval_$l --time=00:20:00 ailab/run.sh 4_evaluate.py $run --locations $l)
    log "$name eval $l job $e"
    evals="$evals $e"
done
for e in $evals; do while squeue -h -j $e | grep -q .; do sleep 60; done; done
log "$name DONE $run"
