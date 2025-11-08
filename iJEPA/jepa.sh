#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/logs/log_%j.err
#SBATCH --time=10:00:00
#SBATCH --partition=booster

MAIN_REPO_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${PYTHONPATH}"

cd $MAIN_REPO_DIR


N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/main_distributed.py \
    --fname /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_cluster.yaml