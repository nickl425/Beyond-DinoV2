#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/LeJEPA/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/LeJEPA/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=92
#SBATCH --gpus=8
#SBATCH --ntasks=1
#SBATCH --mem=900G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:${MAIN_REPO_DIR}/iJEPA:${PYTHONPATH}:${MAIN_REPO_DIR}/SimDINO:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2"

cd $MAIN_REPO_DIR

N_NODES=1
N_GPUS_PER_NODE=8
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/LeJEPA/lejepa/minimal.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=98 +epochs=800 +train_path=/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet/splits/train \
    +val_path=/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet/splits/valid +img_size=128 +checkpoint_path=/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/leJepa/zooscan \
    +resume_from=/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/leJepa/testing/lejepa_128_16_epoch_210.pt