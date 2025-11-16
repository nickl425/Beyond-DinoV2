#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/logs/log_%j.err
#SBATCH --time=00:10:00
#SBATCH --partition=booster

MAIN_REPO_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${PYTHONPATH}"

cd $MAIN_REPO_DIR


DATA_PATH="/p/scratch/hai_aqqua/masterthesis_data"
OUTPUT_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/output"
BATCH_SIZE=512 
EPOCHS=400
N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/main_pretrain.py \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world_size $WORLD_SIZE \
    --train_dataset="/p/scratch/hai_aqqua/masterthesis_data" \
    --batches_per_epoch=5000 \
    --model mae_vit_huge_patch14_dec512d8b \
    --resume /p/project1/hai_aqqua/lechtenboerger1/checkpoints/mae_pretrain_vit_huge.pth \
    --start_epoch 401 \
    --encoder_checkpoint /p/project1/hai_aqqua/lechtenboerger1/checkpoints/mae_pretrain_vit_huge.pth