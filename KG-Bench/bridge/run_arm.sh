#!/bin/bash
# usage: run_arm.sh <arm_name> <graph.pt>
ARM=$1; GRAPH=$2
PY=$HOME/miniconda3/envs/kgbench/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $HOME/ML/Benchmark_GNN_OpenTargets
OUT=$HOME/ML/bridge/runs/$ARM
mkdir -p $OUT
echo "== train $ARM $(date)"; $PY -W ignore scripts/2_train_models.py "$GRAPH" --results-path $OUT/ --config config.json || { echo "TRAIN FAILED"; exit 1; }
echo "== test  $ARM $(date)"; $PY -W ignore scripts/3_test_evaluate.py "$GRAPH" $OUT/ --results-path $OUT/ --config config.json || { echo "TEST FAILED"; exit 1; }
echo "== DONE $ARM $(date)"
