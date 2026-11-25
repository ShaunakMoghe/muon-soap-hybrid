#!/bin/bash
#SBATCH -J upd_geom_subset
#SBATCH -p cpu-small
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0:45:00
#SBATCH -q inferno
#SBATCH -o runs/sbatch/update_geometry_subset_cpu_%j.out
# CPU control for the update-geometry analysis: top / bottom / random choice of
# the rank-r subspace. CKPTS="a.pt b.pt" (sbatch --export=ALL,CKPTS=...), one log
# each: runs/update_geometry_subset_<run dir>_<ckpt>.log.
PROJ=/storage/project/ps-moereasoning-0/smoghe6
SIF=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-25.10.sif
export APPTAINERENV_PYTHONPATH=$PROJ:$PROJ/runs
export APPTAINERENV_OMP_NUM_THREADS=8
export APPTAINER_CACHEDIR=$PROJ/.cache/apptainer
mkdir -p "$PROJ/.cache/apptainer"
cd "$PROJ" || exit 1
for C in $CKPTS; do
    LOG="$PROJ/runs/update_geometry_subset_$(basename "$(dirname "$(dirname "$C")")")_$(basename "$C" .pt).log"
    apptainer exec --cleanenv "$SIF" python "$PROJ/runs/update_geometry_subset_scratch.py" "$C" > "$LOG" 2>&1 || { echo "SUBSET_FAIL $C"; tail -20 "$LOG"; exit 1; }
    tail -1 "$LOG"
done
