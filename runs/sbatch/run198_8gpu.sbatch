#!/bin/bash
#SBATCH -J run198_8gpu
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:8
#SBATCH -c 16
#SBATCH --mem=400G
#SBATCH -t 2:00:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/run198_8gpu_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# Run 198 8-GPU: control to step 500 then SinkSOAP refreshed every 10 steps, lr 0.056 wd 0.025 at 24 x 1024 seed1, 3250 steps, saving OFF (ckpt asserts world_size 1).
# Node atl1-1-03-020-6-0 excluded at submit: bad GPU slot (RUNS.md incidents).
PROJ=/storage/project/ps-moereasoning-0/smoghe6
# GPU preflight. On 2026-11-11 one bad GPU slot failed 14 queued jobs in 3.5
# minutes, each fast failure handing the node to the next job. If any of the
# 8 GPUs cannot create a CUDA context (exit 42): exclude this node from my
# pending GPU jobs, resubmit this run once, and exit before the run dir is
# touched. Any other preflight failure falls through to the run unchanged.
$PROJ/run_container.sh python -c '
import sys, torch
try:
    n = torch.cuda.device_count()
    if n != 8:
        raise RuntimeError(f"device_count={n}")
    for i in range(n):
        torch.zeros(8, device=f"cuda:{i}").sum().item()
except Exception as e:
    print("GPU_PREFLIGHT_FAIL", repr(e))
    sys.exit(42)
print("GPU_PREFLIGHT_OK", n)
'
if [ $? -eq 42 ]; then
    NODE=${SLURMD_NODENAME:-$(hostname -s)}
    echo "GPU_PREFLIGHT_FAIL node=$NODE job=$SLURM_JOB_ID"
    nvidia-smi --query-gpu=index,uuid,compute_mode,memory.used --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    for J in $(squeue -u "$(id -un)" -h -t PD -p gpu-rtxpro-blackwell -o %i); do
        CUR=$(squeue -j "$J" -h -o %x)
        case ",$CUR," in *",$NODE,"*) continue ;; esac
        case "$CUR" in *,*) echo "job $J already excludes 2 nodes; left alone"; continue ;; esac
        scontrol update JobId="$J" ExcNodeList="${CUR:+$CUR,}$NODE" && echo "excluded $NODE for job $J"
    done
    OWN=$(squeue -j "$SLURM_JOB_ID" -h -o %x)
    case "$OWN" in
        *,*) echo "this job already excluded 2 nodes; not resubmitting" ;;
        *) [ "${GUARD_ATTEMPT:-1}" -lt 2 ] && sbatch -A "$SLURM_JOB_ACCOUNT" --exclude="${OWN:+$OWN,}$NODE" --export=ALL,GUARD_ATTEMPT=2 "$PROJ/runs/sbatch/run198_8gpu.sbatch" ;;
    esac
    exit 1
fi
# Gate (empty for most runs): start only if the smoke job of this batch passed this arm. Checked
# before the run dir is touched.
GATE="runs/sbatch/smoke/scale8_ok_sinksoap_on500_lazy10"
if [ -n "$GATE" ]; then
    [ -e "$PROJ/$GATE" ] || { echo "GATE_NOT_PASSED $GATE"; exit 1; }
    echo "GATE_OK $GATE: $(head -c 300 "$PROJ/$GATE")"
fi
# Data supply: one training shard feeds 190 steps; the loader stops when the shards run out.
NEED=$(( (3250 + 189) / 190 )); HAVE=$(ls $PROJ/modded-nanogpt-public/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)
[ "$HAVE" -ge "$NEED" ] || { echo "DATA_SHORT have=$HAVE need=$NEED"; exit 1; }
cd $PROJ/runs/run198_sinksoap_on500_lazy10_lr056_m24_s1 || exit 1
APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=8 $PROJ/variants/train_gpt_sinksoap_on500_lazy10_lr056_m24x1024_seed1.py 1 > stdout.log 2>&1 || { echo RUN198_FAIL; tail -50 stdout.log; exit 1; }
echo RUN198_8GPU_DONE
