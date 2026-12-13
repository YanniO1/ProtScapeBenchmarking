#!/bin/bash
#SBATCH --job-name=cagnn-np
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/nopre_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
cd $CAGNN/CellAwareGNN
python -u scripts/train_pkg_nopre.py --data_path $CAGNN/kg1 --output_path $CAGNN/runs/nopre --seeds 1 --epochs 500 --device cuda:0 --model_name TxGNN --test_size 0.3
