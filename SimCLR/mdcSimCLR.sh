#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/SimCLR/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/SimCLR/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=96
#SBATCH --gpus=8
#SBATCH --ntasks-per-node=1
#SBATCH --mem=900G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"
cd $MAIN_REPO_DIR


N_NODES=1
N_GPUS_PER_NODE=8
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=${N_NODES} \
    --nproc_per_node=${N_GPUS_PER_NODE} \
    --rdzv_id=${SLURM_JOB_ID} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$(scontrol show hostname $SLURM_NODELIST | head -n 1):29510 \
    /home/nick.lechtenboerger/Beyond-DinoV2/SimCLR/main.py \
