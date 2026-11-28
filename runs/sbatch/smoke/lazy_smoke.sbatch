#!/bin/bash
#SBATCH -J lazy_smoke
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0:30:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/lazy_smoke_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# 12-step 1-GPU smoke of variants/train_gpt_sinksoap_on500_lazy10_seed0.py: first GPU execution of the
# lazy-refresh code (compile + optimizer path), ahead of the queued runs. The window opens at step 4 and
# the eigenbases are refreshed every 3 steps, so steps 4, 7, 10 refresh and steps 5, 6, 8, 9, 11 run on
# cached bases; steps 0-3 take the control's path with Gram warm-up.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
LOG=$PROJ/runs/sbatch/smoke/lazy_smoke_run.log
W=/tmp/lazy_smoke_$SLURM_JOB_ID
mkdir -p $W && cd $W || exit 1
sed -E -e 's/train_steps = [0-9]+/train_steps = 12/' -e 's/^CURVATURE_FROM, CURVATURE_UNTIL = 500, 10\*\*9$/CURVATURE_FROM, CURVATURE_UNTIL = 4, 10**9/' -e 's/^REFRESH_EVERY = 10$/REFRESH_EVERY = 3/' $PROJ/variants/train_gpt_sinksoap_on500_lazy10_seed0.py > $W/smoke.py
[ "$(grep -c 'train_steps = 12' $W/smoke.py)" = "1" ] || { echo "SMOKE SED MISS"; exit 1; }
[ "$(grep -c "^CURVATURE_FROM, CURVATURE_UNTIL = 4, 10\*\*9$" $W/smoke.py)" = "1" ] || { echo "SMOKE WINDOW SED MISS"; exit 1; }
[ "$(grep -c "^REFRESH_EVERY = 3$" $W/smoke.py)" = "1" ] || { echo "SMOKE REFRESH SED MISS"; exit 1; }
[ "$(diff $PROJ/variants/train_gpt_sinksoap_on500_lazy10_seed0.py $W/smoke.py | grep -c '^>')" = "3" ] || { echo "SMOKE DIFF NOT 3 LINES"; exit 1; }
ln -sfn $PROJ/modded-nanogpt-public/data data
APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=1 $W/smoke.py 1 > $LOG 2>&1 || { echo SMOKE_FAIL; tail -50 $LOG; exit 1; }
grep -q "^step:12/12 val_loss" $LOG || { echo "SMOKE NO STEP12"; exit 1; }
V12=$(grep -oE 'step:12/12 val_loss:[0-9.]+' $LOG | tail -1 | grep -oE '[0-9.]+$')
echo "step:12/12 val_loss:$V12  recompile lines: $(grep -ci recompil $LOG || true)"
# A finite loss in the range of the earlier 12-step smokes (6.346-6.363); far outside means a broken update.
awk -v v="$V12" 'BEGIN { exit !(v > 6.0 && v < 6.6) }' || { echo "SMOKE VAL OUT OF RANGE $V12"; exit 1; }
echo LAZY_SMOKE_OK
