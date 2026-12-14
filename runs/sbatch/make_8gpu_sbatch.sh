#!/bin/bash
# Write runs/sbatch/run<N>_8gpu.sbatch (8-GPU full-node run with GPU
# preflight guard) and make sure the run dir exists.
# Usage: make_8gpu_sbatch.sh <N> <run_dir_name> <variant_file> <steps> "<description>" [time_limit, default 1:00:00] [gate]
# gate (optional): a path under the project. The run starts only if that file exists when the job
# starts: a smoke job of the same batch writes it when the arm passes there. Submit such a run with
# --dependency=afterok:<smoke job>: it then waits for the whole smoke to pass, and the gate checks its
# own arm again at the start. If the dependency is lifted by hand after a smoke in which some arms
# failed, only the arms that passed can run.
set -eu
N=$1; RUNDIR=$2; VARIANT=$3; STEPS=$4; DESC=$5; TIME=${6:-1:00:00}; GATE=${7:-}
PROJ=/storage/project/ps-moereasoning-0/smoghe6
[ -f "$PROJ/variants/$VARIANT" ] || { echo "missing variant $VARIANT"; exit 1; }
grep -q "train_steps = $STEPS\b" "$PROJ/variants/$VARIANT" || { echo "$VARIANT is not a $STEPS-step script"; exit 1; }
# One training shard (100M tokens) feeds 190 steps of 524,288 tokens. Runs 108, 109, 112 and
# 113 (6500 steps) died at step 3800 on 2026-11-27 with 20 shards on disk.
NEED=$(( (STEPS + 189) / 190 )); HAVE=$(ls "$PROJ"/modded-nanogpt-public/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)
[ "$HAVE" -ge "$NEED" ] || { echo "only $HAVE training shards on disk; $STEPS steps need $NEED"; exit 1; }
mkdir -p "$PROJ/runs/$RUNDIR"
[ -e "$PROJ/runs/$RUNDIR/data" ] || ln -s ../../modded-nanogpt-public/data "$PROJ/runs/$RUNDIR/data"
[ -f "$PROJ/runs/$RUNDIR/meta.txt" ] || printf 'run%s %s 8-GPU @ HEAD\nvariant: variants/%s\n8 GPUs, %s steps, ckpt OFF (world_size assert)\n' "$N" "$DESC" "$VARIANT" "$STEPS" > "$PROJ/runs/$RUNDIR/meta.txt"
sed -e "s|@N@|$N|g" -e "s|@RUNDIR@|$RUNDIR|g" -e "s|@VARIANT@|$VARIANT|g" -e "s|@STEPS@|$STEPS|g" -e "s|@DESC@|$DESC|g" -e "s|@TIME@|$TIME|g" -e "s|@GATE@|$GATE|g" > "$PROJ/runs/sbatch/run${N}_8gpu.sbatch" <<'TEMPLATE'
#!/bin/bash
#SBATCH -J run@N@_8gpu
#SBATCH -p gpu-rtxpro-blackwell
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:8
#SBATCH -c 16
#SBATCH --mem=400G
#SBATCH -t @TIME@
#SBATCH -q inferno
#SBATCH -o runs/sbatch/run@N@_8gpu_%j.out
#SBATCH --exclude=atl1-1-03-020-6-0
# Run @N@ 8-GPU: @DESC@, @STEPS@ steps, saving OFF (ckpt asserts world_size 1).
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
        *) [ "${GUARD_ATTEMPT:-1}" -lt 2 ] && sbatch -A "$SLURM_JOB_ACCOUNT" --exclude="${OWN:+$OWN,}$NODE" --export=ALL,GUARD_ATTEMPT=2 "$PROJ/runs/sbatch/run@N@_8gpu.sbatch" ;;
    esac
    exit 1
fi
# Gate (empty for most runs): start only if the smoke job of this batch passed this arm. Checked
# before the run dir is touched.
GATE="@GATE@"
if [ -n "$GATE" ]; then
    [ -e "$PROJ/$GATE" ] || { echo "GATE_NOT_PASSED $GATE"; exit 1; }
    echo "GATE_OK $GATE: $(head -c 300 "$PROJ/$GATE")"
fi
# Data supply: one training shard feeds 190 steps; the loader stops when the shards run out.
NEED=$(( (@STEPS@ + 189) / 190 )); HAVE=$(ls $PROJ/modded-nanogpt-public/data/fineweb10B/fineweb_train_*.bin 2>/dev/null | wc -l)
[ "$HAVE" -ge "$NEED" ] || { echo "DATA_SHORT have=$HAVE need=$NEED"; exit 1; }
cd $PROJ/runs/@RUNDIR@ || exit 1
APPTAINERENV_CKPT_EVERY=1000000 $PROJ/run_container.sh torchrun --standalone --nproc_per_node=8 $PROJ/variants/@VARIANT@ 1 > stdout.log 2>&1 || { echo RUN@N@_FAIL; tail -50 stdout.log; exit 1; }
echo RUN@N@_8GPU_DONE
TEMPLATE
bash -n "$PROJ/runs/sbatch/run${N}_8gpu.sbatch"
echo "run$N -> runs/$RUNDIR  variants/$VARIANT  ($STEPS steps)"
