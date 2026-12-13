#!/bin/bash
# Steps 4.1-4.3 on the cluster. Prerequisites: step 2 cache, and
#   python -m downstream_tasks.disease_aware.disease_vectors
# Usage (from the repo root): bash scripts/disease_aware/submit_step4.sh
# Gather afterwards: python -m downstream_tasks.disease_aware.gather
set -euo pipefail
mkdir -p outputs/disease_aware/logs
for s in step41_seen step41_baseline step42_lodo step43_esm2; do
    echo "$s: $(sbatch --parsable scripts/disease_aware/$s.sbatch)"
done
