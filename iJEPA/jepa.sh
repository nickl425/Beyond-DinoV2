#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=64
#SBATCH --gpus=7
#SBATCH --ntasks=1
#SBATCH --mem=700G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR


N_NODES=1
N_GPUS_PER_NODE=7
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/main_distributed.py \
    --fname /home/nick.lechtenboerger/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_mdc.yaml