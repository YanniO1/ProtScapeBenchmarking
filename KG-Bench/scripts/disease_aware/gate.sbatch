#!/bin/bash
# Step 2: disease-representation gate (CPU work: SapBERT on 15 texts, Mantel tests).
#SBATCH --job-name=da-gate
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/disease_aware/logs/%x_%j.log
source scripts/disease_aware/common.sh
export CUDA_VISIBLE_DEVICES=""
$PY -W ignore -m downstream_tasks.disease_aware.gate "$@"
echo "== DONE $(date)"
