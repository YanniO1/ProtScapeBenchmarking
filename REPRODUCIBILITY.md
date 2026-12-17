# Reproducing the project

The project uses frozen ProtScape embeddings from [Zenodo record 22645081](https://zenodo.org/records/22645081), model `s2gae_att_k1_fixed_do04_uni5e6`. There are separate workflows for KG-Bench, TxGNN and disease–protein target prediction. They use different evaluation populations; do not compare their AP values as if they were the same test set.

## 1. Start here

Clone the project and record the exact revision used for evaluation:

```bash
git clone https://github.com/YanniO1/ProtScapeBenchmarking.git
cd ProtScapeBenchmarking
git rev-parse HEAD
```

Access to the repository is required. Keep large datasets, model checkpoints, and working directories outside Git. This guide supplements rather than replaces the existing READMEs. The original runs used different environments, so a single environment is not appropriate for the whole project.

| Experiment | Instructions | Saved results |
|---|---|---|
| KG-Bench transfer | [KG-Bench README, track 1](KG-Bench/README.md#track-1-kg-bench-bridge); `KG-Bench/bridge/` | `KG-Bench/results/kgbench/final_test_metrics.csv`, `final_deltas_bootstrap.csv` |
| TxGNN graph arms | [common README](common/README.md), [TxGNN README](TxGNN/README.md) | `common/results/report.md`, `common/results/runs.csv`, logs |
| CellAwareGNN-inspired controls | [CellAwareGNN README](CellAwareGNN/README.md) | `common/results/report.md` |
| Direct disease–protein prediction | [KG-Bench README, track 2](KG-Bench/README.md#track-2-disease-aware-therapeutic-target-scoring) | `KG-Bench/results/disease_aware/{shared_folds,release_folds}/results.csv` |
| Indirect prediction, P0–P9 | [Target benchmark README](common/scripts/target_benchmark/README.md) | `common/results/target_benchmark/{tables,p7,p8}/` |
| Learned pooling, P10–P11 | [Learnable pooling README](common/scripts/target_benchmark/learnable_pooling/README.md) | `common/results/target_benchmark/learnable_pooling/` |
| Score substitution, P12 | [P12 notes](common/docs/target_benchmark_P12.md) | `common/results/target_benchmark/p12/` |

## 2. CPU reproduction of indirect prediction

This route starts with previously exported predictions. It does not need a GPU or access to the original TxGNN checkpoint.

Inputs:

- Ten A/C prediction files, `targets.csv` and `indications.csv` in `common/results/pool/`.
- The shared protein assignments in `KG-Bench/results/disease_aware/shared_folds.json`.
- The original P0 directory (`P0_P2_20261213_152946_2420999` inside `TargetBenchmark_results.zip`). This archive is external to Git. Obtain it from the project authors if authorized, or reconstruct P0 from the raw PrimeKG graph and the official benchmark labels using the linked P0–P9 README. Do not substitute different KG versions or fold files if you want to reproduce the reported numbers.

On a machine with Python 3.12, using Bash:

```bash
python3.12 -m venv "$HOME/protscape-repro-venv"
source "$HOME/protscape-repro-venv/bin/activate"
python -m pip install -r common/scripts/target_benchmark/requirements-reproduction.txt
P0=/path/to/P0_P2_20261213_152946_2420999
OUT="$HOME/protscape-repro-run"
python common/scripts/target_benchmark/reproduce_cpu.py --p0 "$P0" --out "$OUT"
```

Use a new empty working directory. The script checks the score, graph-table and label hashes and the semantic protein fold assignment before running P3–P6 (500 repetitions, seed 42), P7, P12 and its matched-background control. It compares 21 aggregate CSV tables with the saved results (relative tolerance 1e-9, absolute tolerance 1e-10), checks 50 P10 baseline/logistic metric rows, and regenerates the P9 and P12 figures. Output, including the check JSON and individual P7 predictions, stays outside the repository. Do not commit release-derived individual labels or predictions before checking data terms.

Use `--check-only` with the same paths to check an existing run without repeating fitting or simulations. P8 permutations and P10/P11 neural training have their own commands in the linked READMEs. The P9 figure in this check uses the saved P8 summaries; it is not a new permutation experiment.

## 3. Upstream model training

**KG-Bench:** the upstream repository and temporal graph versions are specified in its README. For the final grid, use the five arms (baseline, ESM2, mean ProtScape, armB, armD), seeds 0–4, six GNNs, and the matched negative sampling in `bridge/eval_final.py`. Some bridge scripts contain the original author's absolute paths; adapt them before running. The saved results contain 450 test-metric rows (150 trained models evaluated at three ratios). The original checkpoints and full run directories are not in the snapshot.

**Direct target prediction:** use a ProtScape checkout with the disease-aware overlay as explained in the README. Set `DA_*` paths or edit the local YAML config; obtain Open Targets 24.03 genetic-association data and the release benchmark labels. Build the cache, disease vectors and shared folds before submitting the seen, LODO and original per-disease jobs. The original-fold and shared-fold runs are separate. Preserve the supplied shared assignment and use the same 15 diseases. Three seeds and five validation models per seed were used. The saved per-disease aggregate tables can be inspected without training.

**TxGNN:** the graph route uses the upstream CellAwareGNN code with PrimeKG, the required reverse-edge exclusion patch and a common exported/re-imported test set. Follow `common/README.md`. Its sample Slurm array is the earlier reduced experiment, not the entire final grid. In the final A–F comparison the A–E array index is `(seed-1)*5 + arm_index` (A=0 through E=4); F uses 25, 27, 29, 31 and 33. Account for the separate A/seed-1 re-import run. Confirm that each required checkpoint exists before paper-metric evaluation. The two A/C arms and five seeds are exported by `TxGNN/slurm/score_pairs.sbatch` for the indirect route. Adapt the Slurm account, partition, and data paths to your own setup; use a compute job for training. The original environment is described as Python 3.10 with PyTorch and DGL; exact upstream revisions, dependency versions and checkpoint availability should be confirmed by the graph-training author.

**CellAwareGNN:** scPrimeKG was not obtained and the original CellAwareGNN model was not reproduced. Published baseline numbers are external references; the team's cell-context tests use PrimeKG/TxGNN or frozen-embedding protein models. Do not present those tests as a reproduction of the original model.

## 4. What has actually been checked

A separate CPU check on 16 December 2026 used the team's 13:07 GitHub ZIP snapshot, the P12 contribution and the original P0 work archive. It was not a fresh Git clone or end-to-end recreation of P0. The live remote commit could not be verified in that check.

- P3–P6: four numerical CSV outputs, including all original Monte Carlo replicate rows, were byte-identical to the original private work archive. The two directly comparable committed tables also agreed numerically.
- P7: all seven aggregate tables agreed with the committed snapshot.
- P12: all eight original analysis tables and all four matched-background tables agreed. The 50 corresponding P10 baseline/logistic AP/AUROC rows agreed within floating-point precision.
- P9 and P12 plots were regenerated from the available aggregate tables.
- KG-Bench and direct target metrics were independently re-aggregated from the saved CSVs (450 test-metric rows and 15 shared-fold disease rows). This verifies the reported summaries, not training.

See `common/results/target_benchmark/reproduction_check.json` for the numeric CPU audit. Versions are recorded there. This does not establish exact reproduction on every hardware or software platform.

The remaining items for the final submission are the exact final repository commit; confirmation of upstream revisions and environment exports for both GNN workflows; access instructions for the P0 archive and original checkpoints/test edges (or a regeneration path); and a clear distinction between reported results and fresh reruns. P8 permutations and P10/P11 neural models were not rerun in this check. No new test selection or model fitting beyond the stated CPU reruns is implied.
