#!/bin/bash
# drug4, the two fixes of 12 dec.
#
# Fix 1, the matched baseline (arm `seqm`): the 12 dec run compared `psseq` against
#   `seq`, but the two described different proteins (seq_bags kept the first 4 targets
#   by index, build_bags the 4 present in the most contexts) and `seq` never saw the
#   drug-level ESM-2 term that `psseq` had. `seqm` fixes both, so psseq - seqm differs
#   in ONE thing: whether the bag holds ProtScape's contextual vectors or ESM-2.
# Fix 2, the full width (DIM=0): the 128-d random sketch was inherited from the graph
#   route, where the bags had to stay on the GPU across 500 passes over the graph.
#   Here that does not apply, and the sketch is measured to cost signal
#   (docs/arms-jk.md: AUROC 0.737 against 0.784 for a PCA of the same width).
#
# TWO submissions, in this order. The first is the one that repairs the headline:
#
#   # 1. the matched baseline at the SAME width as the existing results (minutes)
#   sbatch --array=0-3 --export=ALL,ARMS=seqm,DIM=128,OUTDIR=$CAGNN/why/drug4 \
#          $CAGNN/ProtScapeBenchmarking/TxGNN/slurm/drug4_fix.sbatch
#
#   # 2. every arm at ProtScape's own 1,536 numbers, into a SEPARATE folder
#   sbatch --array=0-19 --export=ALL,ARMS="seqm psseq scram ps ridge",DIM=0,OUTDIR=$CAGNN/why/drug4_full \
#          $CAGNN/ProtScapeBenchmarking/TxGNN/slurm/drug4_fix.sbatch
#
# Then read each folder on its own, and never mix the two widths in one table:
#   python -I cmp4.py --out $CAGNN/why/drug4
#   python -I cmp4.py --out $CAGNN/why/drug4_full
#
# The array index carries both arm and shard: arm = ARMS[id / NSHARDS],
# shard = id % NSHARDS. So --array=0-3 with one arm is that arm's four shards.
#
# Cost, MEASURED for the 128-d run of 12 dec and EXTRAPOLATED for the rest:
#   128-d: 2.1 s median per disease, 65 diseases per shard, about 3 min a shard.
#   seqm at any DIM: its instances are ESM-2 (2,560 wide) whatever DIM says, so
#     it stays about 3 min a shard. DIM only changes the ProtScape arms.
#   DIM=0 for ps/psseq/scram: V and U go from 128 to 1,536 inputs, 12 times the
#     work in the attention, so expect 15-30 min a shard. --time=06:00:00 is ample.
# Memory, COMPUTED not measured: the context table is 207 x 2793 x 1536 x 4 B =
#   3.6 GB at DIM=0 (0.3 GB at 128), and `scram` holds a permuted copy, so about
#   7.2 GB of host RAM at the peak, plus the KG (~3 GB) and the ESM-2 dictionary.
#   --mem=48G leaves room. On the GPU: the table itself, plus a batch of 128 bags
#   of at most 828 instances (128 x 828 x 1536 x 4 B = 0.65 GB) and its copies,
#   so under 10 GB of the L40S's 48.
#SBATCH --job-name=drug4fix
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/drug4fix_%A_%a.log

# Racine du travail : CAGNN_ROOT, sinon le dossier depuis lequel on soumet (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

set -uo pipefail
ARMS=${ARMS:-"seqm psseq scram ps ridge"}
DIM=${DIM:-0}
OUTDIR=${OUTDIR:-$CAGNN/why/drug4_full}
NSHARDS=${NSHARDS:-4}

read -r -a A <<< "$ARMS"
ID=${SLURM_ARRAY_TASK_ID:-0}
ARM=${A[$((ID / NSHARDS))]}
SHARD=$((ID % NSHARDS))

if [ -z "${ARM:-}" ]; then
  echo "no arm for array id $ID : ARMS='$ARMS' needs --array=0-$((${#A[@]} * NSHARDS - 1))"
  exit 1
fi

echo "task $ID -> arm $ARM, shard $SHARD of $NSHARDS, dim $DIM, out $OUTDIR"
mkdir -p "$OUTDIR" $CAGNN/logs
module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

python -I -u $REPO/TxGNN/drug4.py \
  --arm "$ARM" --dim "$DIM" --shard "$SHARD" --nshards "$NSHARDS" \
  --out "$OUTDIR"
