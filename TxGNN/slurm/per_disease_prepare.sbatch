#!/bin/bash
# Prepare le cache de l'ABMIL « par maladie » (sacs 1536-d des genes cibles + 100-d alignes).
# Travail CPU (lecture mmap de protein_embeddings.pt, 6,9 Go) ; --gres=gpu:1 exige par la regle du projet, le GPU n'est pas utilise.
# Cout estime (NON MESURE) : sonde de 60 genes = 70 s dont l'essentiel est le chargement du KG et des features ; extraction complete
# 237 017 instances (1,46 Go) : ~10-20 min. Memoire : x1536 1,5 Go + pages mmap + KG (~3 Go) -> 16G suffisent.
#SBATCH --job-name=cagnn-pd-prep
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=per_disease/prepare_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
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
