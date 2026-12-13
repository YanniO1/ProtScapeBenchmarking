#!/bin/bash
# Shared protein-level folds, step 4.1: disease-aware ProtScape + ABMIL on all 15 diseases. One task per seed (0-2), all 5 val folds.
# Extra args go to train.py, e.g. --fold 1 2.
#SBATCH --job-name=das-seen
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=outputs/disease_aware/logs/%x_%A_%a.log
source scripts/disease_aware/common.sh
i=$SLURM_ARRAY_TASK_ID
disease() { $PY -c "from downstream_tasks.disease_aware.settings import DISEASES as D; print(D[$1])"; }
$PY -W ignore -m downstream_tasks.disease_aware.train --shared-folds --mode seen --embedding protscape --seed $i "$@"
echo "== DONE $(date)"
