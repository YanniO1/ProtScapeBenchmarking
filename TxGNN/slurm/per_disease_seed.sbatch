#!/bin/bash
# Per-disease ABMIL: ONE cross-validation seed, ONE disease, ONE source.
# Usage:  sbatch --export=ALL,SEED=1 ProtScapeBenchmarking/TxGNN/slurm/per_disease_seed.sbatch            (Parkinson, 1536-d)
#          sbatch --export=ALL,SEED=1,DISEASE=33577,SOURCE=100 ProtScapeBenchmarking/TxGNN/slurm/per_disease_seed.sbatch
# Estimated cost (NOT MEASURED): 5 folds x 4 trained networks (a, b, c, d) = 20 trainings, ~250 batches of 32 bags per epoch
# (26 positives x ~0.8 + 10x negatives), validation of ~1,200 drugs per epoch, <= 100 epochs: ~1-3 min per training
# -> ~30-60 min per seed on an L40S. GPU memory: table 1.5 GB (x2 for the random variant) + one batch (bags up to ~27,000
# instances x 1536 x 4 B = 0.2 GB per extreme bag). --mem=20G (max 5.9 GB per core of the partition, 4 cores): KG (~3 GB) + 1536-d cache + standardisation (3 GB).
#SBATCH --job-name=cagnn-pd-seed
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=per_disease/seed_%x_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
: "${SEED:?definir SEED (1..5) via --export=ALL,SEED=n}"
DISEASE=${DISEASE:-parkinson}
SOURCE=${SOURCE:-1536}
mkdir -p $CAGNN/per_disease/results
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
python -I -u $REPO/TxGNN/scripts/per_disease_run.py --disease "$DISEASE" --seed "$SEED" --source "$SOURCE"
