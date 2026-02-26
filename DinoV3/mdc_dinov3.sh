#!/bin/sh
#SBATCH --output=DinoV3/output/DinoV3_%j.out
#SBATCH --error=DinoV3/output/DinoV3_%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=100G



MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR



export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(echo $SLURM_JOB_GPUS | sed 's/gpu://g')

N_NODES=1
N_GPUS_PER_NODE=1
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/DinoV3/dinov3/train/train.py \
    --config-file /home/nick.lechtenboerger/Beyond-DinoV2/DinoV3/dinov3/configs/train/dinov3_vitl_pretrain.yaml \
    --output-dir /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/dinov3/testing \