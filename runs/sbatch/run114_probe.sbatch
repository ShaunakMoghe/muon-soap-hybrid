#!/bin/bash
#SBATCH -J run114_probe
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0:45:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/run114_probe_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# Run 114 (1 GPU): rescale-factor probe. First 150 steps of the 3250-step
# schedule on the rank-0 path, twice: rescale off (cosmos_r0_norescale) and
# rescale on (the control). Logs the factor the rescale applies, per matrix
# shape, and val loss at steps 12/25/50/125.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
cd $PROJ/runs/run114_rescale_probe || exit 1
V=$PROJ/variants/train_gpt_cosmos_r0_rescaleprobe_seed0.py
APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=1 $V 1 > stdout.log 2>&1 || { echo RUN114_OFF_FAIL; tail -50 stdout.log; exit 1; }
sed -E 's/^RESCALE_TO_MUON_NORM = False$/RESCALE_TO_MUON_NORM = True/' $V > probe_rescale_on.py
[ "$(grep -c '^RESCALE_TO_MUON_NORM = True$' probe_rescale_on.py)" = "1" ] || { echo "PROBE SED MISS"; exit 1; }
APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=1 $PWD/probe_rescale_on.py 1 > stdout_rescale_on.log 2>&1 || { echo RUN114_ON_FAIL; tail -50 stdout_rescale_on.log; exit 1; }
echo "probe lines: off $(grep -c '^rescale_probe' stdout.log)  on $(grep -c '^rescale_probe' stdout_rescale_on.log)"
grep -h '^step:' stdout.log | grep val_loss
grep -h '^step:' stdout_rescale_on.log | grep val_loss
echo RUN114_PROBE_DONE
