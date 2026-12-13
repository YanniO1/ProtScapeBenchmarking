#!/bin/bash
# Per-disease metric of the article, all saved models (A, B, C, D, F, G, and J, K if finished), seeds 1 to 5.
# Read-only on runs/, logs/, features/, kg1/; writes under
# $CAGNN/diagnostic/paper_metric/. One job = ONE seed (--array=1-5), all its arms, hence 5 independent tasks.
#
# Estimated cost (NOT MEASURED): per task, loading of kg1 and the split (~2-3 min), then per model (8 arms):
# model_initialize (disease profiles, ~1-2 min), loading, 2 full-graph passes + 1 for the pooled check
# (seconds) -> ~15-25 min per seed, ~1.5-2 GPU-h in total for the 5 seeds. D recomputes the attention over 1.1 M instances.
#  --mem=32G : the full graph + the predictor (profiles) + the model; 24 GB suffice for training, we keep a margin.
#  --time=02:00:00 : wide margin over the estimate above.
#SBATCH --job-name=cagnn-paper-metric
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=1-5%4
#SBATCH --output=diagnostic/paper_metric/eval_%a_%A.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
mkdir -p $CAGNN/diagnostic/paper_metric
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
export CAGNN_EXCLUDE_REV=1
python -I -u $REPO/common/scripts/eval_paper_metric.py --seeds "$SLURM_ARRAY_TASK_ID"
