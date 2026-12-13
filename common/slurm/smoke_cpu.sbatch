#!/bin/bash
# Essai de fumee CPU des bras B, C, D sur le VRAI modele (scripts/smoke_cpu.py).
#
# Pourquoi un job : sur le noeud de login, le cgroup de la session plafonne la memoire a 8 Go
# (/sys/fs/cgroup/memory.max = 8589934592) ; un worker du DataLoader du pre-entrainement y a ete tue
# ("killed by signal: Killed") apres l'injection. Le script tourne sur CPU (--device cpu), la GPU
# eventuellement reservee (comme features.sbatch) n'est pas utilisee.
#  --mem=48G : kg1 (4 M d'aretes) + graphe DGL + 4 workers forkes + 1 pas plein-graphe en CPU ; le pic n'est
#    pas mesure (le run sur login est mort a 8 Go), 48 Go laisse de la marge. 24 Go suffisent en GPU (run_arm).
#  --time=02:00:00 : 3 bras x (chargement + 3 pas + 1 pas plein-graphe + validation) ; non mesure.
#SBATCH --job-name=cagnn-smoke-cpu
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke_cpu_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

export CAGNN_EXCLUDE_REV=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
OUT=$CAGNN/smoke_cpu
mkdir -p "$OUT"
for A in B C D; do
  python -I $REPO/common/scripts/smoke_cpu.py --arm "$A" --seed 1 \
    --report "$OUT/report_$A.json" --output-path "$OUT/out" > "$OUT/log_$A.txt" 2>&1 || echo "bras $A : echec (voir $OUT/log_$A.txt)"
done
python -I $REPO/common/scripts/smoke_compare.py "$OUT"/report_B.json "$OUT"/report_C.json "$OUT"/report_D.json
