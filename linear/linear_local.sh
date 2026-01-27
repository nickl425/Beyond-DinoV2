#!/bin/bash

MAIN_REPO_DIR="/home/nick.lechtenboerger/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}/LeJEPA:${MAIN_REPO_DIR}:${MAIN_REPO_DIR}/MAE:${PYTHONPATH}:${MAIN_REPO_DIR}/SimCLR:${PYTHONPATH}:${MAIN_REPO_DIR}/iJEPA:${PYTHONPATH}:${MAIN_REPO_DIR}/SimDINO:${PYTHONPATH}:${MAIN_REPO_DIR}/swav:${PYTHONPATH}:/home/nick.lechtenboerger/AqQua_DinoV2"

cd $MAIN_REPO_DIR

N_NODES=1
N_GPUS_PER_NODE=1

uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/linear/mdc_linear.py \
    --data_path /fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet/splitss