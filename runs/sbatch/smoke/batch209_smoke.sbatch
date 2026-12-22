#!/bin/bash
#SBATCH -J batch209_smoke
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0:20:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/batch209_smoke_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
set -eu
PROJ=/storage/project/ps-moereasoning-0/smoghe6
W=/tmp/batch209_smoke_$SLURM_JOB_ID
mkdir -p "$W" && cd "$W"
ln -sfn "$PROJ/modded-nanogpt-public/data" data
NAMES="cosmos_r0_norescale_constlr_seed0 sinksoap_off1250_constlr_seed0 baseline_ns5_seed0 cosmos_r0_norescale_ns5_seed0 cosmos_r0_norescale_ns5_lr056_m24x1024_seed0"
for NAME in $NAMES; do
    SRC="$PROJ/variants/train_gpt_${NAME}.py"
    PY="$W/${NAME}.py"
    LOG="$PROJ/runs/sbatch/smoke/batch209_smoke_${NAME}_run.log"
    sed -E -e 's/train_steps = [0-9]+/train_steps = 12/' \
           -e 's/^val_tokens = 20 \* 524288$/val_tokens = 2 * 524288/' \
           -e 's/val_step_freq = 125 if step \/ train_steps < 0\.9 else 25/val_step_freq = 12/' "$SRC" > "$PY"
    T0=$(date +%s)
    APPTAINERENV_CKPT_EVERY=1000000 "$PROJ/run_container.sh" torchrun --standalone --nproc_per_node=1 "$PY" 1 > "$LOG" 2>&1 \
        || { echo "SMOKE_FAIL $NAME"; tail -n 20 "$LOG"; exit 1; }
    V12=$(grep -oE '^step:12/12 val_loss:[0-9.]+' "$LOG" | tail -1 | grep -oE '[0-9.]+$')
    MEM=$(grep -oE 'max_memory_allocated: [0-9.]+' "$LOG" | tail -1 | grep -oE '[0-9.]+$')
    [ -n "$V12" ] && [ -n "$MEM" ] || { echo "SMOKE_INCOMPLETE $NAME"; exit 1; }
    echo "SMOKE_OK $NAME ($(( $(date +%s) - T0 ))s) val12=$V12 mem=${MEM}GB"
done
echo "BATCH209_SMOKE_ALL_OK"
