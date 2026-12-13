#!/bin/bash
# Shared protein-level folds, step 4.3: ESM2 (BOS) control, same pipeline. Tasks 0-44: LODO (disease x seed); 45-47: seen, seeds 0-2.
#SBATCH --job-name=das-esm2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=04:00:00
#SBATCH --array=0-47
#SBATCH --output=outputs/disease_aware/logs/%x_%A_%a.log
source scripts/disease_aware/common.sh
i=$SLURM_ARRAY_TASK_ID
disease() { $PY -c "from downstream_tasks.disease_aware.settings import DISEASES as D; print(D[$1])"; }
if [ $i -lt 45 ]; then
    $PY -W ignore -m downstream_tasks.disease_aware.train --shared-folds --mode lodo --embedding esm2 \
        --heldout $(disease $((i / 3))) --seed $((i % 3)) "$@"
else
    $PY -W ignore -m downstream_tasks.disease_aware.train --shared-folds --mode seen --embedding esm2 --seed $((i - 45)) "$@"
fi
echo "== DONE $(date)"
