#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/logs/log_%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=64
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=900G


uv run torchrun --nproc_per_node=4 convert_ckpt.py --input /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov2/big_imgs/81516_4gpu_pre_25012026_204213_vit_small/model_0009374.rank_0.pth --output my_clean_model.pth