#!/bin/bash
# train only (repo's test script is broken; evaluation is done by eval scripts): train_arm.sh <arm> <graph.pt>
ARM=$1; GRAPH=$2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $HOME/ML/Benchmark_GNN_OpenTargets; OUT=$HOME/ML/bridge/runs/$ARM; mkdir -p $OUT
echo "== train $ARM $(date)"
$HOME/miniconda3/envs/kgbench/bin/python -W ignore scripts/2_train_models.py "$GRAPH" --results-path $OUT/ --config config.json && echo "== DONE $ARM $(date)"
