#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=cagnn-timing
#SBATCH --output=logs/timing_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"

# Timed run of train_pkg.py, a single seed.
# Goal: measure the real cost of the two phases, not obtain a result.
# The script is not modified; every output line is timestamped, which is
# enough to date "Starting pretraining...", "Starting finetuning..." and the
# epoch lines the code already prints.

set -euo pipefail

CAGNN=$CAGNN/CellAwareGNN     # le depot clone
DATA=$CAGNN/kg1               # doit deja contenir le decoupage (prep_cpu.py)
OUT=$CAGNN/runs/timing
SEED=1

mkdir -p "$OUT"

module purge
module load gcc cuda
source $BASE/venvs/cagnn/bin/activate

echo "=== $(date) — debut ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, dgl; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| dgl', dgl.__version__)"
echo

cd "$CAGNN"
python -u scripts/train_pkg.py \
    --data_path   "$DATA" \
    --output_path "$OUT" \
    --seeds       "$SEED" \
    --epochs      500 \
    --device      cuda:0 \
    --model_name  TxGNN \
    --test_size   0.3 \
  2>&1 | while IFS= read -r line; do
      printf '%s %s\n' "$(date +%H:%M:%S)" "$line"
  done

echo
echo "=== $(date) — fin ==="
