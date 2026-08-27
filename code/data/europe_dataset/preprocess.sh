#!/bin/bash
#SBATCH --time=03:30:00
#SBATCH --job-name=preprocess_europe
#SBATCH --cpus-per-task=36
#SBATCH --mem=96G
#SBATCH --partition=normal
#SBATCH --output=slurm_%x.out

ml load palma/2024a GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3
source /scratch/tmp/sligensa/efficient-vision-attention/.venv/bin/activate

cd /scratch/tmp/sligensa/efficient-vision-attention

uv run python -m code.data.europe_dataset.preprocess
