#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --job-name=dataset_tile
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --partition=normal,long,requeue
#SBATCH --output=slurm_%x_%A_%a.out

# Step 2 of 2: Process one ALS tile per array task.
# Usage (after setup completes):
#   N=$(wc -l < /scratch/tmp/sligensa/datasets/open_canopy/tile_list_<YEAR>.txt)
#   sbatch --array=0-$((N-1))%50 start_tile_array.sh <YEAR>
#
# The %50 caps concurrent tasks to avoid NFS congestion.
# Adjust up (faster) or down (gentler on filesystem) as needed.

YEAR=${1:?Usage: sbatch --array=0-N%50 start_tile_array.sh <YEAR>}

export PYTHONUNBUFFERED=1

ml load palma/2024a GCCcore/13.3.0 Python/3.12.3

cd /scratch/tmp/sligensa/efficient-vision-attention
uv run python code/data/als_dataset/create_dataset.py \
    --tile-index "$SLURM_ARRAY_TASK_ID" \
    --years "$YEAR" \
    --workers 2 \
    --debug
