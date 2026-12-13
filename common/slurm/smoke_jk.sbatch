#!/bin/bash
# Essai de fumee des bras J et K (graine 1) sur le VRAI modele : 5 pas de pre-entrainement, 3 epoques d'affinage,
# validation a l'epoque 0 puis test final.
# Ecrit UNIQUEMENT sous $CAGNN/smoke_jk/ (ni runs/ ni logs/arm_*). Le script scripts/smoke_jk.py est
# NON TESTE sur GPU. Cout : chargement du kg1 + split (~ quelques minutes) + 2 fois (5 pas + 3 epoques) ; estimation
# ~0,3 GPU-h, NON MESUREE. Memes ressources que run_arm.sbatch.
#SBATCH --job-name=cagnn-smoke-jk
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=smoke_jk/smoke_jk_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
mkdir -p $CAGNN/smoke_jk
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
export CAGNN_EXCLUDE_REV=1
for A in J K; do
  python -I -u $REPO/common/scripts/smoke_jk.py --arm "$A" --seed 1 \
    > "$CAGNN/smoke_jk/log_$A.txt" 2>&1 || echo "bras $A : echec (voir $CAGNN/smoke_jk/log_$A.txt)"
done
cat $CAGNN/smoke_jk/report_J.json $CAGNN/smoke_jk/report_K.json
