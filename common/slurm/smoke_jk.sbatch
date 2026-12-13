#!/bin/bash
# Smoke test of arms J and K (seed 1) on the REAL model: 5 pretraining steps, 3 finetuning epochs,
# validation at epoch 0 then the final test.
# Writes ONLY under $CAGNN/smoke_jk/ (neither runs/ nor logs/arm_*). The script scripts/smoke_jk.py is
# UNTESTED on GPU. Cost: loading kg1 + split (~ a few minutes) + 2 times (5 steps + 3 epochs); estimate
# ~0.3 GPU-h, NOT MEASURED. Same resources as run_arm.sbatch.
#SBATCH --job-name=cagnn-smoke-jk
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=smoke_jk/smoke_jk_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
mkdir -p $CAGNN/smoke_jk
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
export CAGNN_EXCLUDE_REV=1
for A in J K; do
  python -I -u $REPO/common/scripts/smoke_jk.py --arm "$A" --seed 1 \
    > "$CAGNN/smoke_jk/log_$A.txt" 2>&1 || echo "bras $A : echec (voir $CAGNN/smoke_jk/log_$A.txt)"
done
cat $CAGNN/smoke_jk/report_J.json $CAGNN/smoke_jk/report_K.json
