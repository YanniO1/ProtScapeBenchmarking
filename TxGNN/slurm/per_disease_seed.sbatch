#!/bin/bash
# ABMIL « par maladie » : UNE graine de validation croisee, UNE maladie, UNE source.
# Usage :  sbatch --export=ALL,SEED=1 ProtScapeBenchmarking/TxGNN/slurm/per_disease_seed.sbatch            (Parkinson, 1536-d)
#          sbatch --export=ALL,SEED=1,DISEASE=33577,SOURCE=100 ProtScapeBenchmarking/TxGNN/slurm/per_disease_seed.sbatch
# Cout estime (NON MESURE) : 5 plis x 4 reseaux entraines (a, b, c, d) = 20 entrainements, ~250 lots de 32 sacs par epoque
# (26 positifs x ~0,8 + 10x negatifs), validation de ~1 200 medicaments par epoque, <= 100 epoques : ~1-3 min par entrainement
# -> ~30-60 min par graine sur une L40S. Memoire GPU : table 1,5 Go (x2 si variante aleatoire) + un lot (sacs jusqu'a ~27 000
# instances x 1536 x 4 o = 0,2 Go par sac extreme). --mem=20G (max 5,9 Go par coeur de la partition, 4 coeurs) : KG (~3 Go) + cache 1536-d + standardisation (3 Go).
#SBATCH --job-name=cagnn-pd-seed
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=per_disease/seed_%x_%j.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
: "${SEED:?definir SEED (1..5) via --export=ALL,SEED=n}"
DISEASE=${DISEASE:-parkinson}
SOURCE=${SOURCE:-1536}
mkdir -p $CAGNN/per_disease/results
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape
python -I -u $REPO/TxGNN/scripts/per_disease_run.py --disease "$DISEASE" --seed "$SEED" --source "$SOURCE"
