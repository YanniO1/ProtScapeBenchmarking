#!/bin/bash
# Builds the ProtScape features (src/protscape_cagnn/features/build.py) from the real
# 6.9 GB protein_embeddings.pt. JOB WITHOUT GPU.
#
# Partition: sinfo only shows GPU partitions (l40s, h100, mig12gb, mig24gb), no dedicated
# CPU partition. We therefore ask for l40s WITHOUT --gres: no GPU is reserved. To be confirmed.
#
# Resources, and why:
#  --mem=16G : torch.load(mmap=True) does not load the 6.9 GB; the pages read count in the
#    cgroup but are reclaimable. Expected RAM peak: projected + instances (2 x N x 100 x 4 B)
#    + reduceat in float64 (N x 100 x 8 B) + the name lists. With N ~ 1.12 M (6.89 GB file
#    / 6,144 B per float32 vector, dtype not checked): ~2.5 GB. With N ~ 3.06 M (figure
#    implied by §7.2): ~6 GB. 16 GB leaves more than twice the margin of the pessimistic case.
#  --cpus-per-task=4 : a single process; only the matrix product (BLAS) benefits from the cores.
#  --time=01:00:00 : sequential read of 6.9 GB + 207 matrix products + short loops;
#    a few minutes expected, not measured. Wide margin, to adjust after the first run.
#SBATCH --job-name=cagnn-features
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/features_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -euo pipefail
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

PROJECT=$REPO/common
EMB=$BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt
OUT=$CAGNN/features

# -I is mandatory: the .pt comes from a third-party release (a pickle is executable code); the
# script adds src/ to the import path itself, and only that. Run from a folder
# outside the data tree.
cd $CAGNN
python -I -u "$PROJECT/src/protscape_cagnn/features/build.py" --emb "$EMB" --out "$OUT"

echo "--- fichiers ecrits"
ls -l "$OUT"
