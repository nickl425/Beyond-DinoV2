#!/bin/sh
#SBATCH --output=SimDINO/output/sim_%j.out
#SBATCH --error=SimDINO/output/sim_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=48
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --mem=400G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR


N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/train/train.py \
    --config-file /home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/configs/mdc_simdino_config.yaml \
    --output-dir /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/simdino/main \
