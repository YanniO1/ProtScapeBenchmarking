#!/bin/bash
# Sensibilite a l'evaluation, modeles A et C (graine 1) : voir scripts/diagnostic/t6_eval_sensitivity.py.
# Aucun reentrainement. Cout estime ~0,25 GPU-h (chargement du kg1 et du split ~ quelques
# minutes, puis 2 modeles x 3 tirages de negatifs x 3 variantes = 18 passages plein-graphe) : NON MESURE.
# Lecture seule sur runs/ ; ecrit seulement dans $CAGNN/diagnostic/.
#SBATCH --job-name=cagnn-diag-eval
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/diag_eval_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"
set -uo pipefail
module purge; module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate protscape
export CAGNN_EXCLUDE_REV=1
R=$CAGNN/runs; O=$CAGNN/diagnostic
P=$REPO/common/scripts/diagnostic/t6_eval_sensitivity.py
python -I "$P" --tag A --seed 1 --run $R/reimport/TxGNN_1_pregenerated_test/finetune --out $O/eval_sensitivity_A.json
python -I "$P" --tag C --seed 1 --run $R/arms/TxGNN_C_1_pregenerated_test/finetune --out $O/eval_sensitivity_C.json
