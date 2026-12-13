#!/bin/bash
# Smoke test for the shared protein-level folds: 2 diseases, 1 seed, few epochs,
# plus one real repo-baseline run on the shared-fold dataset directory.
#SBATCH --job-name=da-smoke-shared
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/disease_aware/smoke/shared_%j.log
source scripts/disease_aware/common.sh
set -x
D2="MONDO_0005180 EFO_0000685"
$PY -W ignore -m downstream_tasks.disease_aware.train --mode seen --embedding protscape \
    --shared-folds --diseases $D2 --seed 0 --fold 1 --epochs 8 --patience 8 --tag smoke_shared || exit 1
$PY -W ignore -m downstream_tasks.disease_aware.train --mode lodo --heldout MONDO_0005180 \
    --embedding protscape --shared-folds --diseases $D2 --seed 0 --fold 1 --epochs 8 --patience 8 \
    --tag smoke_shared || exit 1
$PY -W ignore -m downstream_tasks.disease_aware.train --mode seen --embedding esm2 \
    --shared-folds --diseases $D2 --seed 0 --fold 1 --epochs 8 --patience 8 --tag smoke_shared || exit 1
$PY -W ignore -m downstream_tasks.disease_aware.baseline --disease MONDO_0005180 --seed 0 --shared-folds || exit 1
echo "== DONE $(date)"
