# Arm A context set — fixed 2026-12-08, BEFORE any Arm A result was seen
Chosen from cell-type names + tissue coverage (context_tissue_counts.csv), PD biology. No test/val metrics used.
Run once; do not edit after seeing results.

| ctx id | CL id | name |
|---|---|---|
| 48  | CL_0000127 | astrocyte |
| 57  | CL_0000129 | microglial cell |
| 56  | CL_0000128 | oligodendrocyte |
| 152 | CL_0002453 | oligodendrocyte precursor cell |
| 118 | CL_0000878 | central nervous system macrophage |
| 202 | CL_4023079 | midbrain-derived inhibitory neuron (nearest to substantia nigra; no dopaminergic ctx exists) |
| 187 | CL_1001474 | medium spiny neuron (striatum, dopaminergic target) |

Features: concat of the 7 x 1536 embeddings (zeros + per-context missing flag when absent),
PCA -> 64 dims fit on the 726 gene rows (unsupervised), appended as [x_old(9) | pca64 | 7 flags].
