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
apptainer exec --cleanenv "$SIF" python "$PROJ/runs/update_geometry_scratch.py" "${CKPT:-runs/run13_warmstart/checkpoints/ckpt_02750.pt}" 2>&1 | tee "$PROJ/runs/update_geometry_run.log"
