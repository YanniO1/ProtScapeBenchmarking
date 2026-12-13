#!/bin/bash
# Read protein_embeddings.pt once and write the compact per-protein cache.
# Submit from the repo root via scripts/disease_aware/submit_step2.sh.
#SBATCH --job-name=da-cache
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
# The academic QOS rejects jobs without a GPU (MinTRES=gres/gpu=1); this job does not use it.
# l40s caps 8 CPUs per GPU and 5.9 GB per CPU, so at most ~47 GB.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/disease_aware/logs/%x_%j.log
source scripts/disease_aware/common.sh
export CUDA_VISIBLE_DEVICES=""
$PY -W ignore -m downstream_tasks.disease_aware.build_cache "$@"
$PY -W ignore -m downstream_tasks.disease_aware.disease_vectors
echo "== DONE $(date)"
