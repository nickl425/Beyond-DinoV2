#!/bin/sh
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=19
#SBATCH -e /home/hk-project-p0021769/hgf_grc7525/repo/iJEPA/output/log_%j.err
#SBATCH --output /home/hk-project-p0021769/hgf_grc7525/repo/iJEPA/output/log_%j.out
#SBATCH --time 00:10:00
#SBATCH --partition=accelerated-h100

source ~/.bashrc
micromamba activate dinov2_2

DATA_PATH="LMDBDataset:split=ALL:root=/home/hk-project-p0021769/hgf_grc7525/workspace/hkfswork/hgf_grc7525-nick/plankton/:extra=*"
OUTPUT_DIR="/home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/iJEPA/output/"
BATCH_SIZE=32
EPOCHS=400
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
    /home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/iJEPA/main_distributed.py \
    --fname /home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/iJEPA/configs/in1k_vith14_ep300.yaml