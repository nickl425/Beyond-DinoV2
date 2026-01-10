#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/swav/logs/log_%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/swav/logs/log_%j.err
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --mem=256G

DATASET_PATH="/fast/project/HFMI_AqQua/masterthesis_nick/masterthesis_data"
EXPERIMENT_PATH="/home/nick.lechtenboerger/Beyond-DinoV2/swav/experiments/swav_200ep_pretrain"
mkdir -p $EXPERIMENT_PATH

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}/LeJEPA:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:${MAIN_REPO_DIR}/iJEPA:${PYTHONPATH}:${MAIN_REPO_DIR}/SimDINO:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2"

cd $MAIN_REPO_DIR

export OMP_NUM_THREADS=8

uv run torchrun --nproc_per_node=4 --standalone /home/nick.lechtenboerger/Beyond-DinoV2/swav/main_swav.py \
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
--epochs 200 \
--batch_size 128 \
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
--wandb_run_name swav_200ep_pretrain \
--pretrained_checkpoint /fast/project/HFMI_AqQua/masterthesis_nick/checkpoints/swav/original/swav_800ep_pretrain.pth.tar
