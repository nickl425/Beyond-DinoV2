#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/logs/log_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=booster

source Beyond-DinoV2/.venv/bin/activate


DATA_PATH="/p/scratch/hai_aqqua/aqqua-dataset/processed/IFCB/mvco_TV"
OUTPUT_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/output"
BATCH_SIZE=1600
EPOCHS=400
N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/main_pretrain.py \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world_size $WORLD_SIZE \
    --train_dataset="/p/scratch/hai_aqqua/aqqua-dataset/processed/IFCB/mvco_TV" \