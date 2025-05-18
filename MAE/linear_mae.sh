#!/bin/sh
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --cpus-per-gpu=19
#SBATCH -e /home/hk-project-p0021769/hgf_grc7525/repo/mae/output/log_%j.err
#SBATCH --output /home/hk-project-p0021769/hgf_grc7525/repo/mae/output/log_%j.out
#SBATCH --time 00:20:00
#SBATCH --partition=dev_accelerated

source ~/.bashrc
micromamba activate dinov2_2


DATA_PATH="LMDBDataset:split=ALL:root=/home/hk-project-p0021769/hgf_grc7525/workspace/hkfswork/hgf_grc7525-nick/plankton/:extra=*"

OUTPUT_DIR="/home/hk-project-p0021769/hgf_grc7525/repo/mae/output/"
BATCH_SIZE=64
EPOCHS=400
N_NODES=1
N_GPUS_PER_NODE=2
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
MODEL_PATH="/home/hk-project-p0021769/hgf_grc7525/repo/mae/output/checkpoint-3107788-epoch0.pth"

torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    /home/hk-project-p0021769/hgf_grc7525/repo/mae/main_linprobe.py \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world_size $WORLD_SIZE \
    --resume $MODEL_PATH \
    --train_dataset="LMDBDataset:split=TRAIN:root=/home/hk-project-p0021769/hgf_grc7525/workspace/hkfswork/hgf_grc7525-nick/data/TrainTestSplits/ZooCamNet/:extra=*" \
    --eval_dataset="LMDBDataset:split=VAL:root=/home/hk-project-p0021769/hgf_grc7525/workspace/hkfswork/hgf_grc7525-nick/data/TrainTestSplits/ZooCamNet/:extra=*" \
    --eval \
    --gray_scale \