#!/bin/bash
#SBATCH --output=MAE/output/log_%j.out
#SBATCH --error=MAE/output/log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=96
#SBATCH --gpus=8
#SBATCH --ntasks-per-node=1
#SBATCH --mem=900G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"
export TORCH_DISTRIBUTED_DEBUG=DETAIL
cd $MAIN_REPO_DIR



DATA_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"
OUTPUT_DIR="/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/no_foreground"
BATCH_SIZE=128 
EPOCHS=400
N_NODES=1
N_GPUS_PER_NODE=8
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone --rdzv-backend=c10d --rdzv-endpoint=localhost:29501 \
    /home/nick.lechtenboerger/Beyond-DinoV2/MAE/main_pretrain.py \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world_size $WORLD_SIZE \
    --train_dataset="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data" \
    --batches_per_epoch=500 \
    --model mae_vit_huge_patch14_dec512d8b \
    --start_epoch 0 \
    --encoder_checkpoint /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/original/mae_pretrain_vit_huge.pth