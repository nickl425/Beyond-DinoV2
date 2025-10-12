#!/bin/sh
#SBATCH --account=hai_aqqua
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/logs/log_%j.out
#SBATCH --error /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/logs/log_%j.err
#SBATCH --time 00:02:00
#SBATCH --partition=booster

N_GPUS=4
N_CPUS=12

MAIN_REPO_DIR=$(pwd)
export PYTHONPATH="${PYTHONPATH}:${MAIN_REPO_DIR}/Beyond-DinoV2"

N_NODES=1
N_GPUS_PER_NODE=4
WORLD_SIZE=$((N_NODES * N_GPUS_PER_NODE))
uv run torchrun \
    --nnodes=$N_NODES \
    --nproc_per_node=$N_GPUS_PER_NODE \
    --standalone \
    /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/linear.py \
    --confiig_file /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/simdinov2/configs/train/vitg14.yaml \
    --output_dir /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/SimDINO/output \

OMP_NUM_THREADS=$N_CPUS PYTHONPATH=/p/project1/hai_aqqua/lechtenboerger1/AqQua-DinoV2 torchrun \
 --standalone --nnodes=1 --nproc_per_node=$N_GPUS dinov2/eval/embeddings.py \
 --config-file dinov2/configs/eval/vits14_reg4_inference_ifcb.yaml \
 --pretrained-weights="/p/project1/hai_aqqua/lechtenboerger1/dinov2_vits14_reg4_pretrain.pth" \
 --dataset="/p/scratch/hai_aqqua/aqqua-dataset/processed/IFCB/mvco_TV/" \
 --num-workers=11 \
 --batch-size=256 \
 --output-dir='/p/project1/hai_aqqua/lechtenboerger1/AqQua-DinoV2/logs/' \
 --parquet-output-dir='/p/scratch/hai_aqqua/lechtenboerger1/embeddings/' \
 --images-per-parquet=5000000 \