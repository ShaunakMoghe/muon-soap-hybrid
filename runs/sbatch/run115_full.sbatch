#!/bin/bash
#SBATCH -J run115_full
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/run115_full_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# Run 115 (1 GPU): SinkSOAP seed 0 with optimizer-state dumps at steps
# 12/50/125/250/500/1000; stops at step 1000 of the 3250-step schedule.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
cd $PROJ/runs/run115_sinksoap_earlydump || exit 1
APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=1 $PROJ/variants/train_gpt_sinksoap_earlydump_seed0.py 1 > stdout.log 2>&1 || { echo RUN115_FAIL; tail -50 stdout.log; exit 1; }
ls -la checkpoints/
echo RUN115_DONE
