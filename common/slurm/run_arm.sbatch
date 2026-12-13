#!/bin/bash
# SLURM array: REDUCED PLAN, 11 tasks, at most 4 in parallel (decision of 2026-12-09).
# Arms A, B, C, D x seeds 1 to 3, WITHOUT arm E, and WITHOUT A seed 1 (already done: reimport_5243225).
# (one run = about 1 h 14 of GPU).
#
# Decoding (runner/arms.py, seed-major order, the 25-task numbering is kept):
#   task = seed_index * 5 + arm_index, with A=0 B=1 C=2 D=3 E=4.
#
#   index  | arm  | seed          index  | arm  | seed          index  | arm  | seed
#      1   |  B   |   1             5    |  A   |   2            10    |  A   |   3
#      2   |  C   |   1             6    |  B   |   2            11    |  B   |   3
#      3   |  D   |   1             7    |  C   |   2            12    |  C   |   3
#                                   8    |  D   |   2            13    |  D   |   3
#   (0 = A seed 1: skipped.  4, 9, 14 = E: not launched.)
#
# EXPLORATORY ARMS F ("constant") and G ("ProtScape + random"): decided AFTER the results of seeds 1 to 3.
# Indices 25 + (seed - 1) * 2 + (0 for F, 1 for G); A..E keep their indices above.
#   index  | arm  | seed          index  | arm  | seed          index  | arm  | seed
#     25   |  F   |   1             27   |  F   |   2            29    |  F   |   3
#     26   |  G   |   1             28   |  G   |   2            30    |  G   |   3
#   (31..34 = F, G seeds 4 and 5.)  Launch:  sbatch --array=25-30%4 ProtScapeBenchmarking/common/slurm/run_arm.sbatch
#   The command line replaces the --array of this script (left as is: reduced plan A..D).
#
# EXPLORATORY ARMS J and K (ProtScape added BETWEEN the two layers, see TxGNN/docs/arms-jk.md): decided after A..G.
# Indices 35 + (seed - 1) * 2 + (0 for J, 1 for K); H and I stay reserved for the "graph" route.
#   index  | arm  | seed          index  | arm  | seed          index  | arm  | seed
#     35   |  J   |   1             39   |  J   |   3            43    |  J   |   5
#     36   |  K   |   1             40   |  K   |   3            44    |  K   |   5
#     37   |  J   |   2             41   |  J   |   4
#     38   |  K   |   2             42   |  K   |   4
#   Launch:  sbatch --array=35-44%4 ProtScapeBenchmarking/common/slurm/run_arm.sbatch   (5 seeds; the command line replaces the --array of this script)
#
# Exact argument: --array=1-3,5-8,10-13%4  (the %4 cap is unchanged: shared GPU quota).
# 11 runs x ~1 h 14 ~ 13.6 h in series; ~3.5 to 4 h with 4 side by side, before D's lengthening (not measured).
#
# Resources:
#  --mem=24G   : 11.85 GB measured on the control (§3.2) + the bags of arms D/E on the CPU (~0.5 GB).
#  --time=03:00:00 : the control took 1 h 14 under a limit of 02:30. Arms D and E add the
#    recomputation of the attention at every epoch and every validation: COST NOT MEASURED, hence the
#    margin. See CellAwareGNN/docs/abmil-pretrain-gap.md for the GPU memory risk of D/E.
#SBATCH --job-name=cagnn-arm
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=1-3,5-8,10-13%4
#SBATCH --output=logs/arm_%a_%A.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
CAGNN="${CAGNN_ROOT:-$SLURM_SUBMIT_DIR}"
BASE="${CAGNN_BASE:-$(dirname "$CAGNN")}"
REPO="${REPO_DIR:-$CAGNN/ProtScapeBenchmarking}"

module purge
module load gcc cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate protscape

# The reverse edge exclusion patch: mandatory (§3.4, §6.4). train.py refuses otherwise.
export CAGNN_EXCLUDE_REV=1

PROJECT=$REPO/common
CAGNN=$CAGNN
# SINGLE test set (export of the control, seed 1) for all seeds: the only export that exists.
# It fixes the test edges; the seed only varies train/valid, the negatives and the init.
# Project decision (2026-12-09), to be mentioned as a LIMITATION in the report.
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
