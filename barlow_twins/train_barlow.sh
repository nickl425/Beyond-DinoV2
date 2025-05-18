#!/bin/sh
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=19
#SBATCH -e /home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/barlow_twins/output/log_%j.err
#SBATCH --output /home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/barlow_twins/output/log_%j.out
#SBATCH --time=00:10:00
#SBATCH --partition=accelerated-h100


source ~/.bashrc
micromamba activate dinov2_2


DATA_PATH="/home/hk-project-p0021769/hgf_grc7525/datasets/imagenet-mini/"
OUTPUT_DIR="/home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/barlow_twins/output"
BATCH_SIZE=512
EPOCHS=1000
N_NODES=1
N_GPUS_PER_NODE=2
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

PYTHONPATH=/home/hk-project-p0021769/hgf_grc7525/repo/Masterproject-plankton-dinov2 torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --standalone \
    /home/hk-project-p0021769/hgf_grc7525/repo/Beyond-DinoV2/barlow_twins/main.py \
    $DATA_PATH \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --checkpoint-dir $OUTPUT_DIR \
    --print-freq 100
