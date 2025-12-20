#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/barlow_twins/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/barlow_twins/logs/log_%j.err
#SBATCH --time=00:05:00
#SBATCH --partition=booster


DATA_PATH="/p/scratch/hai_aqqua/masterthesis_data"
OUTPUT_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/barlow_twins/output"
BATCH_SIZE=400
EPOCHS=1000
N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/barlow_twins/main.py \
    $DATA_PATH \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --checkpoint-dir $OUTPUT_DIR \
    --print-freq 1000 \
    --foregroundCrop \
    --modernization \
    --vit-model vit_base_patch16_224 \
    --optimizer adamw \

