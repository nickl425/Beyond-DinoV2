#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/barlow_twins/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/barlow_twins/logs/log_%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --mem=400G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR


DATA_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data/"
OUTPUT_DIR="/home/nick.lechtenboerger/Beyond-DinoV2/barlow_twins/output"
BATCH_SIZE=256
EPOCHS=1000
N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/barlow_twins/main.py \
    $DATA_PATH \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --checkpoint-dir /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/barlow/original/ \
    --print-freq 100 \
    --workers 16

