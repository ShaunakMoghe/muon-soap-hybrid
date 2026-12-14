#!/bin/bash
#SBATCH -J scale8_smoke
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:8
#SBATCH -c 16
#SBATCH --mem=400G
#SBATCH -t 0:45:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/scale8_smoke_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# 60-step 8-GPU smoke of the five arms at 24 x 1024 (layers x width), ahead of the 3250-step runs of
# that shape (runs 171-198, rule R16 in runs/scale_stats.py). The 1-GPU test of 2026-12-13
# (scale_smoke.sbatch) showed that each script runs at this shape and what it costs on one GPU; this one
# is the first 8-GPU execution: the optimizer's matrices are spread over the 8 processes and gathered
# every step, which one GPU does not exercise. It gives the 8-GPU step time and the peak memory per GPU,
# and it gates the runs: an arm's runs start only if this job wrote that arm's marker
# (runs/sbatch/smoke/scale8_ok_<arm>). Not a training result: 60 steps (the lr schedule is compressed
# into them), validation on 2 batches instead of 20 and every 20 steps.
# Each arm is its seed-0 script at the middle lr of its bracket (the lazy arm at lr 0.04), with three
# lines changed (steps, val tokens, val cadence). An arm's marker covers its runs at every lr: they
# differ from the script tested here in one optimizer constant. The lazy-refresh arm has a fourth: its SinkSOAP window opens at step 20 instead
# of 500, so that steps 20-59 run the cached-basis path with a refresh every 10 steps (its Gram EMAs
# warm up from step 0); it has not run at this shape on any number of GPUs.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
ARMS="baseline:baseline_m24x1024 cosmos_r0_norescale:cosmos_r0_norescale_lr056_m24x1024 cosmos_r512:cosmos_r512_m24x1024 sinksoap:sinksoap_lr056_m24x1024 sinksoap_on500_lazy10:sinksoap_on500_lazy10_m24x1024"
$PROJ/run_container.sh python -c '
import sys, torch
n = torch.cuda.device_count()
if n != 8:
    print("GPU_PREFLIGHT_FAIL device_count", n); sys.exit(42)
for i in range(n):
    torch.zeros(8, device=f"cuda:{i}").sum().item()
print("GPU_PREFLIGHT_OK", n)
' || { echo "GPU_PREFLIGHT_FAIL node=${SLURMD_NODENAME:-$(hostname -s)} job=$SLURM_JOB_ID"; nvidia-smi --query-gpu=index,uuid,compute_mode,memory.used --format=csv; exit 1; }
echo "node ${SLURMD_NODENAME:-$(hostname -s)}"
W=/tmp/scale8_smoke_$SLURM_JOB_ID
mkdir -p $W && cd $W || exit 1
ln -sfn $PROJ/modded-nanogpt-public/data data
RC=0
for PAIR in $ARMS; do
    ARM=${PAIR%%:*}; NAME=${PAIR##*:}
    SRC=$PROJ/variants/train_gpt_${NAME}_seed0.py
    PY=$W/$NAME.py
    LOG=$PROJ/runs/sbatch/smoke/scale8_smoke_${ARM}_run.log
    OK=$PROJ/runs/sbatch/smoke/scale8_ok_$ARM
    rm -f $OK
    [ -f $SRC ] || { echo "SMOKE NO SOURCE $NAME"; RC=1; continue; }
    grep -q 'num_layers=24, model_dim=1024' $SRC || { echo "SMOKE NOT 24x1024 $NAME"; RC=1; continue; }
    NCH=3; WINDOW='s/^$/&/'
    if [ $ARM = sinksoap_on500_lazy10 ]; then NCH=4; WINDOW='s/^CURVATURE_FROM, CURVATURE_UNTIL = 500, 10\*\*9$/CURVATURE_FROM, CURVATURE_UNTIL = 20, 10**9/'; fi
    sed -E -e 's/train_steps = [0-9]+/train_steps = 60/' \
           -e 's/^val_tokens = 20 \* 524288$/val_tokens = 2 * 524288/' \
           -e 's/val_step_freq = 125 if step \/ train_steps < 0\.9 else 25/val_step_freq = 20/' \
           -e "$WINDOW" $SRC > $PY
    [ "$(diff $SRC $PY | grep -c '^>')" = "$NCH" ] || { echo "SMOKE SED MISS $NAME"; RC=1; continue; }
    T0=$(date +%s)
    APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=8 $PY 1 > $LOG 2>&1 \
        || { echo "SMOKE_FAIL $NAME after $(( $(date +%s) - T0 ))s"; grep -m3 -i -E 'out of memory|Error' $LOG | cut -c1-200; tail -5 $LOG | cut -c1-200; RC=1; continue; }
    V60=$(grep -oE '^step:60/60 val_loss:[0-9.]+' $LOG | tail -1 | grep -oE '[0-9.]+$')
    T30=$(grep -oE '^step:30/60 train_time:[0-9.]+' $LOG | head -1 | grep -oE '[0-9.]+$')
    T60=$(grep -oE '^step:60/60 train_time:[0-9.]+' $LOG | head -1 | grep -oE '[0-9.]+$')
    MEM=$(grep -oE 'max_memory_allocated: [0-9.]+' $LOG | tail -1 | grep -oE '[0-9.]+$')
    [ -n "$V60" ] && [ -n "$T30" ] && [ -n "$T60" ] && [ -n "$MEM" ] || { echo "SMOKE INCOMPLETE LOG $NAME (val '$V60' t30 '$T30' t60 '$T60' mem '$MEM')"; RC=1; continue; }
    MS=$(awk -v a="$T30" -v b="$T60" 'BEGIN { printf "%.1f", (b - a) / 30 * 1000 }')
    echo "$NAME ($(( $(date +%s) - T0 ))s): vals $(grep -oE '^step:(0|20|40|60)/60 val_loss:[0-9.]+' $LOG | sed -E 's/^step:([0-9]+)\/60 val_loss:/\1:/' | tr '\n' ' ') step time over steps 30-60: $MS ms  max mem $MEM GB"
    # A finite loss well below the starting 10.8 (the 30-step 1-GPU test ended at 5.89 to 5.95) and memory inside the 96 GB card.
    awk -v v="$V60" -v m="$MEM" 'BEGIN { exit !(v > 4.0 && v < 7.0 && m < 92) }' || { echo "SMOKE OUT OF RANGE $NAME val $V60 mem $MEM"; RC=1; continue; }
    echo "job $SLURM_JOB_ID $(date +%F) val60 $V60 step $MS ms mem $MEM GB" > $OK
done
[ $RC = 0 ] && echo SCALE8_SMOKE_OK
exit $RC
