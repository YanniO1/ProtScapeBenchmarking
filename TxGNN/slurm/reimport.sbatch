#!/bin/bash
#SBATCH --job-name=cagnn-reimp
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=logs/reimport_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
export CAGNN_EXCLUDE_REV=1
cd $CAGNN/CellAwareGNN

set -e

echo "=============== STEP 1: export of the control arm's test set ==============="
python -u scripts/export_testset.py --data_path $CAGNN/kg1 --out_dir $CAGNN/testset_pkg_seed1 --seed 1 --test_size 0.3

echo "=============== STEP 2: retraining on the re-imported test set ==============="
python -u scripts/train_pkg_reimport.py --data_path $CAGNN/kg1 --output_path $CAGNN/runs/reimport --test_set_path $CAGNN/testset_pkg_seed1/test_edges_nodeid.csv --seeds 1 --epochs 500 --device cuda:0 --model_name TxGNN --test_size 0.3 --skip_disease_eval

echo "=============== TERMINE ==============="
