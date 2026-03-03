#!/bin/sh
#SBATCH --output=dinov3/output/dinov3_%j.out
#SBATCH --error=dinov3/output/dinov3_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=18
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --mem=200G



MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/dinov3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR

export TORCHELASTIC_ERROR_FILE=torch_elastic_error.json


N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/train/train.py \
    --config-file /home/nick.lechtenboerger/Beyond-DinoV2/dinov3/dinov3/configs/train/dinov3_vitl_pretrain.yaml \
    --output-dir /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing5 \