#!/bin/bash
# one stream per seed: all three arms sequentially
S=$1; B=$HOME/ML/bridge
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$HOME/miniconda3/envs/kgbench/bin/python
G_baseline=$(ls $HOME/ML/Benchmark_GNN_OpenTargets/results/*_graph.pt | head -1)
for A in baseline protscape esm2; do
  case $A in baseline) G=$G_baseline;; protscape) G=$B/graphs/protscape_graph.pt;; esm2) G=$B/graphs/esm2_graph.pt;; esac
  O=$B/runs_seeds/$A/seed$S/; mkdir -p $O
  echo "== $A seed$S $(date)"; $PY -W ignore $B/seeded_train.py $S $G $O && echo "== DONE $A seed$S $(date)"
done
