#!/bin/bash
# Suite de tests complete (CPU, donnees synthetiques + les vraies couches de TxGNN pour test_h1).
# Lancer depuis la racine du travail :  cd $CAGNN_ROOT && sbatch ProtScapeBenchmarking/common/slurm/tests.sbatch
# Un job : sur le noeud de login la session est plafonnee a 8 Go et test_h1 / test_perdisease depassent la limite de temps.
#SBATCH --job-name=cagnn-tests
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tests_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet.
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
