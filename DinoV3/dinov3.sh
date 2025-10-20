#!/bin/sh
#SBATCH --account=hai_aqqua
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/logs/log_%j.out
#SBATCH --error /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/logs/log_%j.err
#SBATCH --time 00:04:00
#SBATCH --partition=booster

N_GPUS=4
N_CPUS=12

MAIN_REPO_DIR=$(pwd)
export PYTHONPATH="${PYTHONPATH}:${MAIN_REPO_DIR}/DinoV3"

N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/dinov3/train/train.py \
    --config-file /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/dinov3/configs/train/dinov3_vit7b16_pretrain.yaml \
    --output-dir /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/DinoV3/output \