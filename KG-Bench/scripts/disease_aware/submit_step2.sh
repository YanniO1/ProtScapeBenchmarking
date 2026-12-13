#!/bin/bash
# Step 2 on the cluster: cache build, then the gate once the cache job succeeds.
# Run prep first, on a node with internet:
#   python -m downstream_tasks.disease_aware.prep_external
# Usage (from the repo root): bash scripts/disease_aware/submit_step2.sh
set -euo pipefail
mkdir -p outputs/disease_aware/logs
cache=$(sbatch --parsable scripts/disease_aware/cache.sbatch)
gate=$(sbatch --parsable --dependency=afterok:$cache scripts/disease_aware/gate.sbatch)
echo "cache job $cache, gate job $gate (after cache)"
