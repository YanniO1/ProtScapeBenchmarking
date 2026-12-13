#!/bin/bash
# The step-4 grid again on the shared protein-level folds, where a test protein is
# absent from training for every disease. Prerequisite (seconds, login node is fine):
#   python -m downstream_tasks.disease_aware.shared_folds
# Usage (from the repo root): bash scripts/disease_aware/submit_shared.sh
# Gather afterwards: python -m downstream_tasks.disease_aware.gather --tag shared
set -euo pipefail
mkdir -p outputs/disease_aware/logs
test -f outputs/disease_aware/cache/shared_folds.json || {
    echo "Missing shared_folds.json; run downstream_tasks.disease_aware.shared_folds first" >&2
    exit 1
}
for s in shared_seen shared_baseline shared_lodo shared_esm2; do
    echo "$s: $(sbatch --parsable scripts/disease_aware/$s.sbatch)"
done
