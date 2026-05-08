#!/bin/bash
#SBATCH --job-name=kws_exit_ft
#SBATCH --account=bislam
#SBATCH --partition=short
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/logs/%x_%j.out
#SBATCH --error=outputs/logs/%x_%j.err

set -euo pipefail

cd /home/bluitel/ECE556FinalProj/project
source /home/bluitel/miniconda3/etc/profile.d/conda.sh
conda activate marl-audio

python -m src.training.finetune_early_exits \
  --checkpoint outputs/checkpoints/agents.pt \
  --epochs 5 \
  --train-limit 4000 \
  --val-limit 1000 \
  --batch-size 64 \
  --device cuda \
  --lambda-kd 0.3 \
  --temperature 3.0 \
  --out outputs/checkpoints/agents_early_exit_finetuned.pt
