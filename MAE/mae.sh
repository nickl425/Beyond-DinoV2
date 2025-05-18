#!/bin/sh
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=19
#SBATCH -e /home/hk-project-p0021769/hgf_grc7525/repo/mae/output/log_%j.err
#SBATCH --output /home/hk-project-p0021769/hgf_grc7525/repo/mae/output/log_%j.out
#SBATCH --time 00:20:00
#SBATCH --partition=accelerated-h100

source ~/.bashrc
micromamba activate dinov2_2


DATA_PATH="LMDBDataset:split=ALL:root=/home/hk-project-p0021769/hgf_grc7525/workspace/hkfswork/hgf_grc7525-nick/plankton/:extra=*"
OUTPUT_DIR="/home/hk-project-p0021769/hgf_grc7525/repo/mae/output/"
BATCH_SIZE=1600
EPOCHS=400
N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))

torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    /home/hk-project-p0021769/hgf_grc7525/repo/mae/main_pretrain.py \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world_size $WORLD_SIZE \
    --train_dataset="LMDBDataset:split=ALL:root=/home/hk-project-p0021769/hgf_grc7525/workspace/hkfswork/hgf_grc7525-nick/data/lmdb_without_labels/IFCB_with_metadata/:extra=*" \