#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=2
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimCLR/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimCLR/logs/log_%j.err
#SBATCH --time=00:03:00
#SBATCH --partition=booster


MAIN_REPO_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${PYTHONPATH}"

cd $MAIN_REPO_DIR

N_NODES=2
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

srun uv run torchrun \
    --nnodes=${N_NODES} \
    --nproc_per_node=${N_GPUS_PER_NODE} \
    --rdzv_id=${SLURM_JOB_ID} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$(scontrol show hostname $SLURM_NODELIST | head -n 1):29500 \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimCLR/main.py