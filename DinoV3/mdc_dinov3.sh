#!/bin/sh
#SBATCH --output=DinoV3/output/DinoV3_%j.out
#SBATCH --error=DinoV3/output/DinoV3_%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=2
#SBATCH --ntasks=1
#SBATCH --mem=256G

N_GPUS=2

MAIN_REPO_DIR=$(pwd)
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${PYTHONPATH}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS

N_NODES=1
N_GPUS_PER_NODE=2
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/DinoV3/dinov3/train/train.py \
    --config-file /home/nick.lechtenboerger/Beyond-DinoV2/DinoV3/dinov3/configs/train/dinov3_vitl_pretrain.yaml \
    --output-dir /home/nick.lechtenboerger/Beyond-DinoV2/DinoV3/output \