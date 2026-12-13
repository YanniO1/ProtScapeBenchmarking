#!/bin/bash
# Prepares the per-disease ABMIL cache (1536-d bags of the target genes + aligned 100-d ones).
# CPU work (mmap read of protein_embeddings.pt, 6.9 GB); --gres=gpu:1 is required by the project rule, the GPU is not used.
# Estimated cost (NOT MEASURED): probe of 60 genes = 70 s, mostly KG and feature loading; full extraction of
# 237,017 instances (1.46 GB): ~10-20 min. Memory: x1536 1.5 GB + mmap pages + KG (~3 GB) -> 16G is enough.
#SBATCH --job-name=cagnn-pd-prep
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=per_disease/prepare_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
mkdir -p $CAGNN/per_disease
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
python -I -u $REPO/TxGNN/scripts/per_disease_prepare.py
