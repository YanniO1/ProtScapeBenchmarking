#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=cagnn-timing
#SBATCH --output=logs/timing_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"

# Run chronometre de train_pkg.py, une seule graine.
# Objectif : mesurer le cout reel des deux phases, pas obtenir un resultat.
# Le script n'est pas modifie ; chaque ligne de sortie est horodatee, ce qui
# suffit a dater "Starting pretraining...", "Starting finetuning..." et les
# lignes d'epoque que le code imprime deja.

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
