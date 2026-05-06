#!/bin/bash
#SBATCH --output=MAE/output/sim_%j.out
#SBATCH --error=MAE/output/sim_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=100G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR


DATA_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"
OUTPUT_DIR="/home/nick.lechtenboerger/Beyond-DinoV2/MAE/output"
BATCH_SIZE=32 
EPOCHS=100
N_NODES=1
N_GPUS_PER_NODE=1
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))


uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    /home/nick.lechtenboerger/Beyond-DinoV2/MAE/main_pretrain.py \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world_size $WORLD_SIZE \
    --train_dataset $DATA_PATH \
    --batches_per_epoch=5000 \
    --model mae_vit_huge_patch14_dec512d8b \
    --resume /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/main/checkpoint-94627-epoch20.pth \
    --visualize_and_exit \
    --compare_and_exit \
    --checkpoint1 /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/main/checkpoint-94627-epoch2.pth \
    --checkpoint2 /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/mae/main/checkpoint-94627-epoch20.pth \
    --checkpoint1_label "Continued Training Epoch 2" \
    --checkpoint2_label "Continued Training Epoch 20" \
    --checkpoint1_model mae_vit_huge_patch14 \
    --checkpoint2_model mae_vit_huge_patch14 \
    --comparison_pdf comparisonseeddecoderEpoch2.pdf \
    --num_vis_images 8 \
    --exclude_indices 3 6