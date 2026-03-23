#!/bin/bash
#SBATCH --output=/home/nick.lechtenboerger/Beyond-DinoV2/linear/logs/linear_log%j.out
#SBATCH --error=/home/nick.lechtenboerger/Beyond-DinoV2/linear/logs/linear_log%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=20
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --mem=100G

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/dinov3:${MAIN_REPO_DIR}/LeJEPA:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:${MAIN_REPO_DIR}/iJEPA:${PYTHONPATH}:${MAIN_REPO_DIR}/SimDINO:${PYTHONPATH}:${MAIN_REPO_DIR}/swav:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2${PYTHONPATH}:/home/nick.lechtenboerger/AqQua-pytorch-lmdb-dataloader2/src"

cd $MAIN_REPO_DIR

N_NODES=1
N_GPUS_PER_NODE=1
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE --rdzv-backend=c10d --rdzv-endpoint=localhost:29504 \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/linear/mdc_linear.py \
    --data_path /fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet/splits \
    --cache_dir /fast/project/HFMI_AqQua/masterthesis_nick/embedding_cache/ZooScan \
    --csv_path /home/nick.lechtenboerger/Beyond-DinoV2/linear/zooscan_benchmark_results.csv \
    --checkpoints_file /home/nick.lechtenboerger/Beyond-DinoV2/linear/scratch_checkpoints.yaml