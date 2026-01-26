#!/bin/bash
#SBATCH --output=MAE/output/sim_%j.out
#SBATCH --error=MAE/output/sim_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --mem=900G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${PYTHONPATH}"

cd $MAIN_REPO_DIR


DATA_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"
OUTPUT_DIR="/home/nick.lechtenboerger/Beyond-DinoV2/MAE/output"
BATCH_SIZE=128 
EPOCHS=400
N_NODES=1
N_GPUS_PER_NODE=4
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
    --train_dataset="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data" \
    --batches_per_epoch=5000 \
    --resume /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/MAE/output/checkpoint-12814118-epoch20.pth \
    --visualize_and_exit \