#!/bin/bash
# Part (A), GPU half: TxGNN scores for the protein-level pooling.
#
# Scores (disease -> every drug) for the 15 diseases of ProtScape's therapeutic-target
# task, from a model that is ALREADY TRAINED. Nothing is retrained; runs/ is read only.
# The CPU half (pooling to proteins + grading) is pool_targets.py and needs no GPU.
#
#   sbatch ProtScapeBenchmarking/TxGNN/slurm/score_pairs.sbatch                       # arm A (= TxGNN as shipped), seed 1
#   sbatch --export=ALL,ARM=C,SEED=1 ProtScapeBenchmarking/TxGNN/slurm/score_pairs.sbatch   # the best ProtScape arm
#
# Arm A is the one that answers the question as asked: it IS TxGNN. Arm C is worth a
# second run, because "ProtScape inside TxGNN, pooled to proteins" is then directly
# comparable to "ProtScape used on its own", which is the whole project in one table.
#
# Then, on a login node (no GPU, about 3 min):
#   python -I pool_targets.py --scores $CAGNN/why/pool/scores_A_1.csv
#   python -I pool_targets.py --scores $CAGNN/why/pool/scores_A_1.csv --how mean
# and for the references that need no model at all:
#   python -I pool_targets.py --baseline popularity
#   python -I pool_targets.py --baseline random
#
# Cost, EXTRAPOLATED from the paper-metric eval, which does the same work:
#   loading the KG and the split ~2-3 min, model_initialize ~1-2 min, then ONE
#   full-graph pass over 15 x 7,957 = 119,355 pairs (seconds). Call it 10 min.
#   --time=01:00:00 and --mem=32G are the eval's own figures, which held.
#SBATCH --job-name=score-pairs
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/score_pairs_%x_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
ARM=${ARM:-A}
SEED=${SEED:-1}
mkdir -p $CAGNN/why/pool $CAGNN/logs
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
export CAGNN_EXCLUDE_REV=1

python -I -u $REPO/TxGNN/scripts/score_pairs.py \
  --arm "$ARM" --seed "$SEED"
