#!/bin/bash
#SBATCH --output=/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/main/logs/swav_log_%j.out
#SBATCH --error=/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/main/logs/swav_log_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=64
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --mem=256G

DATASET_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"
EXPERIMENT_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/main"
mkdir -p $EXPERIMENT_PATH

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR

uv run torchrun --nnodes=1 --nproc_per_node=4 --standalone --rdzv-backend=c10d --rdzv-endpoint=localhost:29501 /home/nick.lechtenboerger/Beyond-DinoV2/swav/main_swav.py \
--data_path $DATASET_PATH \
--nmb_crops 2 6 \
--size_crops 224 96 \
--min_scale_crops 0.14 0.05 \
--max_scale_crops 1. 0.14 \
--crops_for_assign 0 1 \
--temperature 0.1 \
--epsilon 0.05 \
--sinkhorn_iterations 3 \
--feat_dim 128 \
--nmb_prototypes 3000 \
--queue_length 0 \
--epochs 100 \
--batch_size 256 \
--base_lr 4.8 \
--final_lr 0.0048 \
--freeze_prototypes_niters 313 \
--wd 0.000001 \
--warmup_epochs 10 \
--start_warmup 0.3 \
--arch resnet50 \
--use_fp16 true \
--sync_bn pytorch \
--dump_path $EXPERIMENT_PATH \
--wandb_run_name swav_200ep_pretrain_scratch \
--checkpoint_freq 10 \
--pretrained_checkpoint /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/original/swav_800ep_pretrain.pth.tar
