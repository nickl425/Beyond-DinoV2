#!/bin/bash


source .venv/bin/activate

DATA_PATH="/home/nick/Documents/data/data/mvco_TV/"  
BATCH_SIZE=32
EPOCHS=400

N_NODES=1
N_GPUS_PER_NODE=1
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    --standalone \
    iJEPA/main_distributed.py \
    --fname iJEPA/configs/in1k_vit_l_14_ep300.yaml \
