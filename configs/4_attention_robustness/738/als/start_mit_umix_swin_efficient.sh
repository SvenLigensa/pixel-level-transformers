#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --job-name=swin_efficient_738
#SBATCH --cpus-per-task=10
#SBATCH --mem=110G
#SBATCH --partition=d0giesek,gpu4090
#SBATCH --gres=gpu:2
#SBATCH --output=slurm_%x.out

ml load palma/2024a GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3
source /scratch/tmp/sligensa/efficient-vision-attention/.venv/bin/activate

cd /scratch/tmp/sligensa/efficient-vision-attention

NPROC_PER_NODE=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}')
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / NPROC_PER_NODE))
export MKL_NUM_THREADS=$((SLURM_CPUS_PER_TASK / NPROC_PER_NODE))

get_free_port() {
    python3 -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()"
}
MASTER_PORT=$(get_free_port)

torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$MASTER_PORT -m code.main \
    --cfg configs/4_attention_robustness/738/als/mit_umix_swin_efficient.yaml
