#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/logs/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=20
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=000G


uv run python /home/nick.lechtenboerger/Beyond-DinoV2/misc/split.py