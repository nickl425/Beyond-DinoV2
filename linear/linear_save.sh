#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:1
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/logs/log_%j.err
#SBATCH --time=00:10:00
#SBATCH --partition=booster

MAIN_REPO_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}"

cd $MAIN_REPO_DIR

N_NODES=1
N_GPUS_PER_NODE=1
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/linear_save.py \
    --data_path /p/scratch/hai_aqqua/masterthesis_data/labeld/ZooScanNet/splits