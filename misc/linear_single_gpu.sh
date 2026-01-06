#!/bin/bash
#SBATCH --account=hai_aqqua
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:1
#SBATCH --output=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/logs/log_%j.out
#SBATCH --error=/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/logs/log_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=booster

MAIN_REPO_DIR="/p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2"
export PYTHONPATH="${MAIN_REPO_DIR}/DinoV3:${MAIN_REPO_DIR}:${PYTHONPATH}"

cd $MAIN_REPO_DIR

uv run python /p/project1/hai_aqqua/lechtenboerger1/Beyond-DinoV2/linear/linear.py