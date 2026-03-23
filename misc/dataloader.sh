#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/logs/log_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=64
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=200G


uv run torchrun /home/nick.lechtenboerger/Beyond-DinoV2/misc/dataloader.py