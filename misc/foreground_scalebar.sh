#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/logs/log_%j.err
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=100G


MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR


uv run torchrun --standalone --rdzv-backend=c10d --rdzv-endpoint=localhost:29504 /home/nick.lechtenboerger/Beyond-DinoV2/misc/foreground_scalebar.py