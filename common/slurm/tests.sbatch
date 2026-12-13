#!/bin/bash
# Full test suite (CPU, synthetic data + the real TxGNN layers for test_h1).
# Run from the working root:  cd $CAGNN_ROOT && sbatch ProtScapeBenchmarking/common/slurm/tests.sbatch
# One job: on the login node the session is capped at 8 GB and test_h1 / test_perdisease exceed the time limit.
#SBATCH --job-name=cagnn-tests
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tests_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from.
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

export CAGNN_EXCLUDE_REV=1 CAGNN_ROOT="$CAGNN" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
cd "$REPO/common"
python -I -u -m unittest discover -s tests -p "test_*.py" -v
