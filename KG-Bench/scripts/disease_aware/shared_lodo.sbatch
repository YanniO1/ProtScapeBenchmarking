#!/bin/bash
# Shared protein-level folds, step 4.2: leave-one-disease-out, 15 held-out diseases x 3 seeds, all 5 val folds per task.
#SBATCH --job-name=das-lodo
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=08:00:00
#SBATCH --array=0-44
#SBATCH --output=outputs/disease_aware/logs/%x_%A_%a.log
source scripts/disease_aware/common.sh
i=$SLURM_ARRAY_TASK_ID
disease() { $PY -c "from downstream_tasks.disease_aware.settings import DISEASES as D; print(D[$1])"; }
$PY -W ignore -m downstream_tasks.disease_aware.train --shared-folds --mode lodo --embedding protscape \
    --heldout $(disease $((i / 3))) --seed $((i % 3)) "$@"
echo "== DONE $(date)"
