# Sourced by the disease_aware sbatch scripts. Paths come from env vars, with defaults.
#   DA_REPO     repository root (default: the sbatch submit directory)
#   DA_PYTHON   python of the protscape conda env
# Data paths (inference_root, cache_dir, output_dir, ...) are in configs/disease_aware.yaml,
# overridable as DA_<KEY> env vars; sbatch exports the submitting shell's environment.
set -euo pipefail
REPO=${DA_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
PY=${DA_PYTHON:-$HOME/miniconda3/envs/protscape/bin/python}
cd "$REPO"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes read the prep cache only
echo "== $SLURM_JOB_NAME ${SLURM_ARRAY_TASK_ID:-} on $(hostname) $(date) repo=$REPO"
