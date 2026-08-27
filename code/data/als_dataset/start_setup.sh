#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --job-name=dataset_setup
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --partition=normal,long,requeue
#SBATCH --output=slurm_%x_%j.out

# Step 1 of 2: Build VRTs, resample ALS tiles, write tile lists.
# After this finishes, submit the array job:
#   N=$(wc -l < /scratch/tmp/sligensa/datasets/open_canopy/tile_list_2021.txt)
#   sbatch --array=0-$((N-1))%50 start_tile_array.sh 2021

export PYTHONUNBUFFERED=1

ml load palma/2024a GCCcore/13.3.0 Python/3.12.3

cd /scratch/tmp/sligensa/efficient-vision-attention
uv venv
source .venv/bin/activate
uv sync

uv run python code/data/als_dataset/create_dataset.py --setup --debug
