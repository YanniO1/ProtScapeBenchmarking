#!/bin/bash
# Per-disease ABMIL: the 5 seeds as an array (one task = one seed).
# By default Parkinson / 1536-d; for another disease or the 100-d source:
#   sbatch --export=ALL,DISEASE=33577 ProtScapeBenchmarking/TxGNN/slurm/per_disease_array.sbatch
#   sbatch --export=ALL,SOURCE=100    ProtScapeBenchmarking/TxGNN/slurm/per_disease_array.sbatch
# Recommended order: sbatch per_disease_prepare.sbatch, then sbatch --dependency=afterok:<prepare_id> per_disease_array.sbatch
# Estimated cost (NOT MEASURED): see per_disease_seed.sbatch, x5 -> ~2.5-5 GPU-h for one disease; the 5 secondary diseases
# (63-94 positives, larger balanced lists but the same folds): same order of magnitude each.
#SBATCH --job-name=cagnn-pd-arr
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --array=1-5%4
#SBATCH --output=per_disease/arr_%x_%A_%a.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
DISEASE=${DISEASE:-parkinson}
SOURCE=${SOURCE:-1536}
mkdir -p $CAGNN/per_disease/results
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
python -I -u $REPO/TxGNN/scripts/per_disease_run.py --disease "$DISEASE" --seed "$SLURM_ARRAY_TASK_ID" --source "$SOURCE"
