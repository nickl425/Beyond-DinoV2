#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/LeJEPA/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/LeJEPA/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=96
#SBATCH --gpus=8
#SBATCH --ntasks=1
#SBATCH --mem=900G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/dinov3:${MAIN_REPO_DIR}/LeJEPA:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:${MAIN_REPO_DIR}/iJEPA:${PYTHONPATH}:${MAIN_REPO_DIR}/SimDINO:${PYTHONPATH}:${MAIN_REPO_DIR}/swav:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR

N_NODES=1
N_GPUS_PER_NODE=8
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/LeJEPA/lejepa/train.py +resume_from=/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/leJepa/scratch/checkpoint_epoch_run4_200.pt