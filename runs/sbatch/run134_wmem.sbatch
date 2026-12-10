#!/bin/bash
#SBATCH -J run134_wmem
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 3:30:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/run134_wmem_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# Run 134 (1 GPU): the no-rescale control, seed 0, 3250 steps, unchanged
# variant, with a checkpoint every 250 steps and every checkpoint kept
# (CKPT_KEEP_LAST). Diagnostic for runs/weight_memory_scratch.py: how much of
# the block weights at step K is still in the weights at step t, next to the
# weight-decay kernel. No loss claim comes from this run.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
NEED=$(( (3250 + 189) / 190 )); HAVE=$(ls $PROJ/modded-nanogpt-public/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)
[ "$HAVE" -ge "$NEED" ] || { echo "DATA_SHORT have=$HAVE need=$NEED"; exit 1; }
cd $PROJ/runs/run134_control_wmem || exit 1
APPTAINERENV_CKPT_EVERY=250 APPTAINERENV_CKPT_KEEP_LAST=100 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=1 $PROJ/variants/train_gpt_cosmos_r0_norescale_seed0.py 1 > stdout.log 2>&1 || { echo RUN134_FAIL; tail -50 stdout.log; exit 1; }
ls -la checkpoints | awk '{print $5, $9}'
grep -h '^step:' stdout.log | grep val_loss | tail -3
echo RUN134_WMEM_DONE
