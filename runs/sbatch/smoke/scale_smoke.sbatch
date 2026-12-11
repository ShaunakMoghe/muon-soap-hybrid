#!/bin/bash
#SBATCH -J scale_smoke
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/scale_smoke_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# 30-step 1-GPU smoke of the four arms (Muon, the no-rescale control, rank 512, SinkSOAP) at two larger
# model shapes, 24 x 1024 and 16 x 1024 (layers x width; the runs so far are 12 x 768). It answers three
# things before a larger model is planned: does each script run at that size, what is the peak GPU memory
# (the scripts process 64 sequences per GPU at a time at any GPU count, so the 1-GPU peak is the 8-GPU
# per-GPU peak), and what does a step cost. Not a training result: 30 steps, validation on 2 batches
# instead of 20 and every 10 steps, so that step_avg at steps 20 and 30 is free of compile time. One GPU
# does the 8 micro-batches of a step in sequence, so its step time is an upper bound for 8 GPUs.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
W=/tmp/scale_smoke_$SLURM_JOB_ID
mkdir -p $W && cd $W || exit 1
ln -sfn $PROJ/modded-nanogpt-public/data data
RC=0
for SHAPE in "24 1024" "16 1024"; do
    set -- $SHAPE; L=$1; DM=$2
    for ARM in baseline cosmos_r0_norescale cosmos_r512 sinksoap; do
        SRC=$PROJ/variants/train_gpt_${ARM}_seed0.py
        PY=$W/${ARM}_${L}x${DM}.py
        LOG=$PROJ/runs/sbatch/smoke/scale_smoke_${ARM}_${L}x${DM}_run.log
        sed -E -e "s/num_layers=12, model_dim=768/num_layers=$L, model_dim=$DM/" \
               -e 's/train_steps = [0-9]+/train_steps = 30/' \
               -e 's/^val_tokens = 20 \* 524288$/val_tokens = 2 * 524288/' \
               -e 's/val_step_freq = 125 if step \/ train_steps < 0\.9 else 25/val_step_freq = 10/' $SRC > $PY
        [ "$(diff $SRC $PY | grep -c '^>')" = "4" ] || { echo "SMOKE SED MISS $ARM ${L}x${DM}"; RC=1; continue; }
        T0=$(date +%s)
        APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=1 $PY 1 > $LOG 2>&1 \
            || { echo "SMOKE_FAIL $ARM ${L}x${DM} after $(( $(date +%s) - T0 ))s"; grep -m3 -i -E 'out of memory|Error' $LOG | cut -c1-200; tail -5 $LOG | cut -c1-200; RC=1; continue; }
        echo "$ARM ${L}x${DM} ($(( $(date +%s) - T0 ))s): $(grep -E '^step:(10|20|30)/30 ' $LOG | sed -E 's/ train_time:[0-9.]+s//' | tr '\n' ' ') $(grep -o 'max_memory_allocated: [0-9.]* GB' $LOG)"
    done
done
[ $RC = 0 ] && echo SCALE_SMOKE_OK
exit $RC
