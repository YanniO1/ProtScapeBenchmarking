#!/bin/bash
# usage: rerun_missing.sh <arm> <seed>   (clears partial outputs, retrains)
A=$1; S=$2; B=$HOME/ML/bridge
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case $A in protscape) G=$B/graphs/protscape_graph.pt;; esm2) G=$B/graphs/esm2_graph.pt;; esac
O=$B/runs_seeds/$A/seed$S/; rm -rf "$O"; mkdir -p "$O"
echo "== $A seed$S $(date)"; $HOME/miniconda3/envs/kgbench/bin/python -W ignore $B/seeded_train.py $S $G $O && echo "== DONE $A seed$S $(date)"
