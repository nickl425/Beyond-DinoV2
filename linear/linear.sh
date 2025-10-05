#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/logs/log_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=booster

source Beyond-DinoV2/.venv/bin/activate

MAIN_REPO_DIR=$(pwd)
export PYTHONPATH="${PYTHONPATH}:${MAIN_REPO_DIR}/Beyond-DinoV2"

N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/linear.py