#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/logs/log_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=booster

source .venv/bin/activate



N_NODES=1
N_GPUS_PER_NODE=2
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

# Use torchrun for distributed training
torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/main_distributed.py \
    --fname /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/iJEPA/configs/in1k_vit_h_14_ep300_cluster.yaml