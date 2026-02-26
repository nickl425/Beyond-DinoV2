#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=20
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=100G


uv run /home/nick.lechtenboerger/Beyond-DinoV2/misc/max_num_pixels.py