#!/bin/sh
#SBATCH --account=hai_aqqua
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/logs/log_%j.out
#SBATCH --error /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/logs/log_%j.err
#SBATCH --time 00:10:00
#SBATCH --partition=booster

N_GPUS=4
N_CPUS=12

MAIN_REPO_DIR=$(pwd)
export PYTHONPATH="${PYTHONPATH}:${MAIN_REPO_DIR}/Beyond-DinoV2"

N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/simdinov2/train/train.py \
    --config-file /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/simdinov2/configs/simdino_config.yaml \
    --output-dir /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/output \