#!/bin/bash
#SBATCH -J upd_geom
#SBATCH -p cpu-small
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0:45:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/update_geometry_cpu_%j.out
# CPU analysis of saved checkpoints: Muon vs SinkSOAP vs rank-r update geometry.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
SIF=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-25.10.sif
export APPTAINERENV_PYTHONPATH=$PROJ
export APPTAINERENV_OMP_NUM_THREADS=8
export APPTAINER_CACHEDIR=$PROJ/.cache/apptainer
mkdir -p "$PROJ/.cache/apptainer"
cd "$PROJ"
# Default: the run 13 checkpoint at step 2750 -> runs/update_geometry_run.log.
# CKPTS="a.pt b.pt ..." (sbatch --export=ALL,CKPTS=...) analyses other states,
# one log each: runs/update_geometry_<run dir>_<ckpt>.log.
# GEOM_OPTS="--profile-in=<json>" or "--profile-out=<json>" is passed through.
if [ -z "${CKPTS:-}" ]; then
    apptainer exec --cleanenv "$SIF" python "$PROJ/runs/update_geometry_scratch.py" runs/run13_warmstart/checkpoints/ckpt_02750.pt ${GEOM_OPTS:-} 2>&1 | tee "$PROJ/runs/update_geometry_run.log"
else
    for C in $CKPTS; do
        LOG="$PROJ/runs/update_geometry_$(basename "$(dirname "$(dirname "$C")")")_$(basename "$C" .pt).log"
        apptainer exec --cleanenv "$SIF" python "$PROJ/runs/update_geometry_scratch.py" "$C" ${GEOM_OPTS:-} > "$LOG" 2>&1 || { echo "GEOMETRY_FAIL $C"; tail -20 "$LOG"; exit 1; }
        tail -1 "$LOG"
    done
fi
