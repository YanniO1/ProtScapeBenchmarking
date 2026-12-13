#!/bin/bash
# CPU smoke test of arms B, C, D on the REAL model (scripts/smoke_cpu.py).
#
# Why a job: on the login node, the session cgroup caps memory at 8 GB
# (/sys/fs/cgroup/memory.max = 8589934592); a pretraining DataLoader worker was killed there
# ("killed by signal: Killed") after the injection. The script runs on CPU (--device cpu); the GPU
# possibly reserved (as in features.sbatch) is not used.
#  --mem=48G : kg1 (4 M edges) + DGL graph + 4 forked workers + 1 full-graph step on CPU; the peak is
#    not measured (the run on login died at 8 GB), 48 GB leaves a margin. 24 GB suffice on GPU (run_arm).
#  --time=02:00:00 : 3 arms x (loading + 3 steps + 1 full-graph step + validation); not measured.
#SBATCH --job-name=cagnn-smoke-cpu
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/smoke_cpu_%j.log

# Working root: CAGNN_ROOT, otherwise the folder you submit from (cd $CAGNN_ROOT && sbatch ...).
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
