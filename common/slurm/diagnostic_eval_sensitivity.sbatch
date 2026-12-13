#!/bin/bash
# Evaluation sensitivity, models A and C (seed 1): see scripts/diagnostic/t6_eval_sensitivity.py.
# No retraining. Estimated cost ~0.25 GPU-h (loading of kg1 and the split ~ a few
# minutes, then 2 models x 3 negative draws x 3 variants = 18 full-graph passes): NOT MEASURED.
# Read-only on runs/; writes only in $CAGNN/diagnostic/.
#SBATCH --job-name=cagnn-diag-eval
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/diag_eval_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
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
