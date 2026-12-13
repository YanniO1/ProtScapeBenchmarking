#!/bin/bash
# Metrique « par maladie » de l'article, tous les modeles sauvegardes (A, B, C, D, F, G, et J, K si termines), graines 1 a 5.
# Lecture seule sur runs/, logs/, features/, kg1/ ; ecrit sous
# $CAGNN/diagnostic/paper_metric/. Un job = UNE graine (--array=1-5), tous ses bras, donc 5 taches independantes.
#
# Cout estime (NON MESURE) : par tache, chargement du kg1 et du decoupage (~2-3 min), puis par modele (8 bras) :
# model_initialize (profils de maladies, ~1-2 min), chargement, 2 passages plein-graphe + 1 pour la verification poolee
# (secondes) -> ~15-25 min par graine, ~1,5-2 GPU-h au total pour les 5 graines. D recalcule l'attention sur 1,1 M d'instances.
#  --mem=32G : le graphe complet + le predicteur (profils) + le modele ; 24 Go suffisent pour l'entrainement, on garde de la marge.
#  --time=02:00:00 : marge large sur l'estimation ci-dessus.
#SBATCH --job-name=cagnn-paper-metric
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=1-5%4
#SBATCH --output=diagnostic/paper_metric/eval_%a_%A.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
mkdir -p $CAGNN/diagnostic/paper_metric
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
export CAGNN_EXCLUDE_REV=1
python -I -u $REPO/common/scripts/eval_paper_metric.py --seeds "$SLURM_ARRAY_TASK_ID"
