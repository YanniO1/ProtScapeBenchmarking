# common: the code shared by `TxGNN/` and `CellAwareGNN/`

Inject **ProtScape** protein vectors (207 cell contexts, 14,782 genes, 1,536 dimensions) into **TxGNN** (through the
CellAwareGNN repository, PrimeKG) for drug-disease prediction, and measure what that adds.
CS-433 project (EPFL), computed on SCITAS Kuma.
The commands below are run from `$CAGNN_ROOT`, the folder that contains the repository (see [`../README.md`](../README.md)).

Three routes, which are not comparable with each other (different exams):

| Route | What it does | Code |
|---|---|---|
| **Graph** | overwrites the random vectors of TxGNN's `gene/protein` nodes, full retraining, metric of the CellAwareGNN article, 1,165 diseases, 5 seeds | `common/src/protscape_cagnn/`, `common/scripts/eval_paper_metric.py`, `common/paired.py` |
| **Light** | a small ABMIL or a per-disease kernel regression on the frozen vectors, no graph | `common/src/protscape_cagnn/perdisease/`, `TxGNN/{drug2,drug4,cmp4}.py`, `CellAwareGNN/prot2.py` |
| **Pooled** | TxGNN scores pooled at protein level (ProtScape's task) | `TxGNN/scripts/score_pairs.py`, `TxGNN/pool_targets.py` |

## Setup and paths

Conda environment `protscape` (python 3.10, torch, dgl, scikit-learn, pandas, matplotlib). No path is hard-coded:

- `CAGNN_ROOT`: working folder that contains this repository and the data (`kg1/`, `features/`, `runs/`, `logs/`, and the
  clone of the upstream model `CellAwareGNN/`, not to be confused with the `CellAwareGNN/` folder of this repository).
  Default: the parent folder of this repository.
- `CAGNN_BASE`: folder that contains `primekg/` and the ProtScape release (`Protscape_release_final/`). Default: the parent of `CAGNN_ROOT`.
- `REPO_DIR`: path of the repository, only if it is not `$CAGNN_ROOT/ProtScapeBenchmarking`.
- The `sbatch` scripts write their logs to `logs/` **relative to the submission folder**: submit from `CAGNN_ROOT`
  (`cd $CAGNN_ROOT && sbatch ProtScapeBenchmarking/common/slurm/<script>.sbatch`). Submit from a shell where the `protscape`
  environment is not active (`conda deactivate`), otherwise the job fails within seconds.

Data and models (`kg1/`, `features/`, `runs/`, `*.pt`...) are not in the repository (see `.gitignore`).

## Run order

```bash
# 0. CellAwareGNN: clone the upstream repository into $CAGNN_ROOT/CellAwareGNN, then apply the required patch
#    (exclusion of reverse edges; train.py refuses to run without CAGNN_EXCLUDE_REV=1)
cd $CAGNN_ROOT/CellAwareGNN && git apply ../ProtScapeBenchmarking/common/patches/txgnn-exclude-rev.patch
cp ../ProtScapeBenchmarking/TxGNN/legacy/cluster/{export_testset,audit_overlap,train_pkg_reimport,train_pkg_nopre}.py scripts/

cd $CAGNN_ROOT
# 1. TxGNN baseline: test set export then re-import (arm A, seed 1)
sbatch ProtScapeBenchmarking/TxGNN/slurm/reimport.sbatch
# 2. ProtScape vectors -> per-gene features (job without training)
sbatch ProtScapeBenchmarking/common/slurm/features.sbatch
# 3. Graph arms: one run = one array task, ~1 h 14 of GPU (indices: header of slurm/run_arm.sbatch)
#    task = (seed-1)*5 + {A:0,B:1,C:2,D:3,E:4}; F,G: 25-34; J,K: 35-44
sbatch --array=1-3,5-8,10-13%4 ProtScapeBenchmarking/common/slurm/run_arm.sbatch
# 4. Scoring with the article's metric (one task per seed), then paired contrasts
sbatch --array=1-5 ProtScapeBenchmarking/common/slurm/eval_paper_metric.sbatch
python -I ProtScapeBenchmarking/common/paired.py          # -> diagnostic/paper_metric/{summary.csv,paired_intervals.txt}
# 5. Light route, drug level (258 diseases)
sbatch ProtScapeBenchmarking/TxGNN/slurm/drug4_fix.sbatch     # then: python -I ProtScapeBenchmarking/TxGNN/cmp4.py --out why/drug4
python -I ProtScapeBenchmarking/TxGNN/drug2.py; python -I ProtScapeBenchmarking/CellAwareGNN/prot2.py   # kernel regression (39 and 15 diseases)
# 6. Pooled route: TxGNN at protein level (arms A and C, seeds 1-5)
sbatch --export=ALL,ARM=A,SEED=1 ProtScapeBenchmarking/TxGNN/slurm/score_pairs.sbatch
python -I ProtScapeBenchmarking/TxGNN/pool_targets.py --scores $CAGNN_ROOT/why/pool/scores_A_1.csv
```

Seeds vary training, validation, negatives and initialisation; **the test set is the same for the five seeds**
(seed 1 export). The intervals "over seeds" are Student t intervals on the five per-seed differences.

## Tests

Unit tests (CPU, synthetic data, plus the real TxGNN layers for `test_h1.py`):

```bash
cd $CAGNN_ROOT && sbatch ProtScapeBenchmarking/common/slurm/tests.sbatch      # a few minutes; log in logs/tests_<job>.log
# or, for a single file:  CUDA_VISIBLE_DEVICES= python -I -m unittest tests.test_arms   (from `common/`)
```

## Contents of `common/`

| Folder or file | Contents |
|---|---|
| `src/protscape_cagnn/` | `features/` (bags, projection, permutation), `injection/` (matching, injection, ABMIL, arms J/K), `runner/` (arms A-K, training), `eval/` (article metric, log parser), `perdisease/` (per-disease ABMIL) |
| `why.py`, `paired.py` | the shared library of the light route; the paired contrasts of the graph arms |
| `scripts/` | scoring (`eval_paper_metric.py`), figures (`make_figs.py`), smoke tests, diagnostics `diagnostic/t1...t6` |
| `slurm/` | the shared `sbatch` scripts (features, arms, scoring, tests) |
| `patches/` | `txgnn-exclude-rev.patch`: required patch of the upstream repository |
| `results/` | [`report.md`](results/report.md): every number of both parts with the file it comes from; [`pool/`](results/pool/): the drug-level predictions before pooling, for trying other pooling rules; `runs.csv` and the logs of the diagnostic runs (paths as recorded at the time) |
| `docs/` | measurement notes (metric, diagnostic, known limitations) |
