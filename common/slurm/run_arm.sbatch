#!/bin/bash
# Tableau SLURM : PLAN REDUIT, 11 taches, 4 au plus en parallele (decision du 2026-12-09).
# Bras A, B, C, D x graines 1 a 3, SANS le bras E, et SANS A graine 1 (deja fait : reimport_5243225).
# (un run = environ 1 h 14 de GPU).
#
# Decodage (runner/arms.py, ordre seed-major, numerotation a 25 taches conservee) :
#   tache = indice_graine * 5 + indice_bras, avec A=0 B=1 C=2 D=3 E=4.
#
#   indice | bras | graine        indice | bras | graine        indice | bras | graine
#      1   |  B   |   1             5    |  A   |   2            10    |  A   |   3
#      2   |  C   |   1             6    |  B   |   2            11    |  B   |   3
#      3   |  D   |   1             7    |  C   |   2            12    |  C   |   3
#                                   8    |  D   |   2            13    |  D   |   3
#   (0 = A graine 1 : ecarte.  4, 9, 14 = E : non lances.)
#
# BRAS EXPLORATOIRES F (« constant ») et G (« ProtScape + hasard ») : decides APRES les resultats des graines 1 a 3.
# Indices 25 + (graine - 1) * 2 + (0 pour F, 1 pour G) ; A..E gardent leurs indices ci-dessus.
#   indice | bras | graine        indice | bras | graine        indice | bras | graine
#     25   |  F   |   1             27   |  F   |   2            29    |  F   |   3
#     26   |  G   |   1             28   |  G   |   2            30    |  G   |   3
#   (31..34 = F, G graines 4 et 5.)  Lancer :  sbatch --array=25-30%4 ProtScapeBenchmarking/common/slurm/run_arm.sbatch
#   La ligne de commande remplace le --array de ce script (laisse tel quel : plan reduit A..D).
#
# BRAS EXPLORATOIRES J et K (ProtScape ajoute ENTRE les deux couches, voir TxGNN/docs/arms-jk.md) : decides apres A..G.
# Indices 35 + (graine - 1) * 2 + (0 pour J, 1 pour K) ; H et I restent reservees a la voie « graphe ».
#   indice | bras | graine        indice | bras | graine        indice | bras | graine
#     35   |  J   |   1             39   |  J   |   3            43    |  J   |   5
#     36   |  K   |   1             40   |  K   |   3            44    |  K   |   5
#     37   |  J   |   2             41   |  J   |   4
#     38   |  K   |   2             42   |  K   |   4
#   Lancer :  sbatch --array=35-44%4 ProtScapeBenchmarking/common/slurm/run_arm.sbatch   (5 graines ; la ligne de commande remplace le --array de ce script)
#
# Argument exact : --array=1-3,5-8,10-13%4  (le plafond %4 est inchange : quota GPU partage).
# 11 runs x ~1 h 14 ~ 13,6 h en serie ; ~3,5 a 4 h a 4 de front, avant l'allongement de D (non mesure).
#
# Ressources :
#  --mem=24G   : 11,85 Go mesures sur le temoin (§3.2) + les sacs des bras D/E sur le CPU (~0,5 Go).
#  --time=03:00:00 : le temoin faisait 1 h 14 sous une limite de 02:30. Les bras D et E ajoutent le
#    recalcul de l'attention a chaque epoque et a chaque validation : COUT NON MESURE, d'ou la
#    marge. Voir CellAwareGNN/docs/abmil-pretrain-gap.md pour le risque de memoire GPU de D/E.
#SBATCH --job-name=cagnn-arm
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=1-3,5-8,10-13%4
#SBATCH --output=logs/arm_%a_%A.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

# Le correctif d'exclusion des aretes inverses : obligatoire (§3.4, §6.4). train.py refuse sinon.
export CAGNN_EXCLUDE_REV=1

PROJECT=$REPO/common
CAGNN=$CAGNN
# Jeu de test UNIQUE (export du temoin, graine 1) pour toutes les graines : seul export existant.
# Il fixe les aretes de test ; la graine ne fait varier que train/valid, les negatifs et l'init.
# Decision du projet (2026-12-09), a mentionner comme LIMITE dans le rapport.
TESTSET=$CAGNN/testset_pkg_seed1/test_edges_nodeid.csv

cd "$CAGNN/CellAwareGNN"
python -u "$PROJECT/src/protscape_cagnn/runner/train.py" \
    --task-id "$SLURM_ARRAY_TASK_ID" \
    --repo "$CAGNN/CellAwareGNN" \
    --data_path "$CAGNN/kg1" \
    --output_path "$CAGNN/runs/arms" \
    --features "$CAGNN/features" \
    --test_set_path "$TESTSET" \
    --device cuda:0
