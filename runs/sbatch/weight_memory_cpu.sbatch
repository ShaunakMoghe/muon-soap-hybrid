#!/bin/bash
#SBATCH -J weight_memory
#SBATCH -p cpu-small
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0:45:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/weight_memory_cpu_%j.out
# CPU analysis: how much of the block weights at one checkpoint is still in
# the weights at a later one, next to the weight-decay kernel k(K, t).
# Run 134: the unchanged no-rescale control, 1 GPU, seed 0, lr 0.04 / wd
# 0.025, a checkpoint every 250 steps. Submitted to start after run 134 ends
# well (sbatch --dependency=afterok:<job of run 134>).
PROJ=/storage/project/ps-moereasoning-0/smoghe6
SIF=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-25.10.sif
export APPTAINERENV_PYTHONPATH=$PROJ:$PROJ/runs
export APPTAINERENV_OMP_NUM_THREADS=8
export APPTAINER_CACHEDIR=$PROJ/.cache/apptainer
mkdir -p "$PROJ/.cache/apptainer"
cd "$PROJ" || exit 1
RUN=run134_control_wmem
LOG="$PROJ/runs/weight_memory_$RUN.log"
ls "$PROJ"/runs/$RUN/checkpoints/ckpt_*.pt > /dev/null 2>&1 || { echo "WEIGHT_MEMORY_NO_CHECKPOINTS $RUN"; exit 1; }
apptainer exec --cleanenv "$SIF" python "$PROJ/runs/weight_memory_scratch.py" 0.04 0.025 3250 "$PROJ"/runs/$RUN/checkpoints/ckpt_*.pt > "$LOG" 2>&1 || { echo "WEIGHT_MEMORY_FAIL $RUN"; tail -20 "$LOG"; exit 1; }
cat "$LOG"
echo WEIGHT_MEMORY_CPU_DONE
