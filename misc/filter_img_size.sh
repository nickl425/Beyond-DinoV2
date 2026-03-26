#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=700G


uv run torchrun --rdzv-backend=c10d --rdzv-endpoint=localhost:29507 /home/nick.lechtenboerger/Beyond-DinoV2/misc/filter_img_size.py