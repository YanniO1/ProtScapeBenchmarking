#!/bin/bash
# Construit les features ProtScape (src/protscape_cagnn/features/build.py) sur le vrai
# protein_embeddings.pt de 6,9 Go. JOB SANS GPU.
#
# Partition : sinfo ne montre que des partitions GPU (l40s, h100, mig12gb, mig24gb), pas de
# partition CPU dediee. On demande donc l40s SANS --gres : aucun GPU n'est reserve. A confirmer.
#
# Ressources, et pourquoi :
#  --mem=16G : torch.load(mmap=True) ne charge pas les 6,9 Go ; les pages lues comptent dans le
#    cgroup mais sont recuperables. Pic de RAM attendu : projected + instances (2 x N x 100 x 4 o)
#    + reduceat en float64 (N x 100 x 8 o) + les listes de noms. Avec N ~ 1,12 M (fichier de
#    6,89 Go / 6 144 o par vecteur float32, dtype non verifie) : ~2,5 Go. Avec N ~ 3,06 M (chiffre
#    implicite du §7.2) : ~6 Go. 16 Go laisse plus de deux fois la marge du cas pessimiste.
#  --cpus-per-task=4 : un seul processus ; seul le produit matriciel (BLAS) profite des coeurs.
#  --time=01:00:00 : lecture sequentielle de 6,9 Go + 207 produits matriciels + boucles courtes ;
#    quelques minutes attendues, non mesurees. Marge large, a ajuster apres le premier passage.
#SBATCH --job-name=cagnn-features
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/features_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -euo pipefail
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

PROJECT=$REPO/common
EMB=$BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt
OUT=$CAGNN/features

# -I obligatoire : le .pt vient d'une release tierce (un pickle est du code executable) ; le
# script ajoute lui-meme src/ au chemin d'import, et seulement lui. Lance depuis un dossier
# exterieur a l'arborescence des donnees.
cd $CAGNN
python -I -u "$PROJECT/src/protscape_cagnn/features/build.py" --emb "$EMB" --out "$OUT"

echo "--- fichiers ecrits"
ls -l "$OUT"
