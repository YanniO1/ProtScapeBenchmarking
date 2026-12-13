#!/bin/bash
# Step 4.1 reference: the repo's per-disease ABMIL (downstream_tasks.run, unchanged), 15 diseases x 3 seeds.
# Needs the release reachable as ../ProtScape_release from the repo root (configs/paths.yaml).
#SBATCH --job-name=das-base
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --array=0-44
#SBATCH --output=outputs/disease_aware/logs/%x_%A_%a.log
source scripts/disease_aware/common.sh
i=$SLURM_ARRAY_TASK_ID
disease() { $PY -c "from downstream_tasks.disease_aware.settings import DISEASES as D; print(D[$1])"; }
$PY -W ignore -m downstream_tasks.disease_aware.baseline --disease $(disease $((i / 3))) --seed $((i % 3)) --shared-folds "$@"
echo "== DONE $(date)"
