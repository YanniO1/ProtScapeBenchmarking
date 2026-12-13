#!/bin/bash
# ABMIL « par maladie » : les 5 graines en tableau (une tache = une graine).
# Par defaut Parkinson / 1536-d ; pour une autre maladie ou la source 100-d :
#   sbatch --export=ALL,DISEASE=33577 ProtScapeBenchmarking/TxGNN/slurm/per_disease_array.sbatch
#   sbatch --export=ALL,SOURCE=100    ProtScapeBenchmarking/TxGNN/slurm/per_disease_array.sbatch
# Ordre conseille : sbatch per_disease_prepare.sbatch, puis sbatch --dependency=afterok:<id_prepare> per_disease_array.sbatch
# Cout estime (NON MESURE) : voir per_disease_seed.sbatch, x5 -> ~2,5-5 GPU-h pour une maladie ; les 5 maladies secondaires
# (positifs 63-94, listes equilibrees plus grandes mais memes plis) : meme ordre de grandeur chacune.
#SBATCH --job-name=cagnn-pd-arr
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --array=1-5%4
#SBATCH --output=per_disease/arr_%x_%A_%a.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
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
