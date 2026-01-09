#!/bin/sh
#SBATCH --output=SimDINO/output/sim_%j.out
#SBATCH --error=SimDINO/output/sim_%j.err
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=32
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --mem=900G

N_GPUS=4

MAIN_REPO_DIR=$(pwd)
export PYTHONPATH="${PYTHONPATH}:${MAIN_REPO_DIR}/Beyond-DinoV2"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS

N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/train/train.py \
    --config-file /home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/simdinov2/configs/mdc_simdino_config.yaml \
    --output-dir /home/nick.lechtenboerger/Beyond-DinoV2/SimDINO/output \
