# Timed CellAwareGNN run: what to know before launching

Goal: **measure** the cost of the two training phases, not get a result. This is the
figure that decides whether injecting ProtScape embeddings into the node features is
feasible, and therefore what comes next.

## Three findings from the repository that determine the shape of the run

**1. We measure `train_pkg.py`, not `train_pkg_u.py`.**
`train_pkg_u.py` requires `--test_set_path_format`, a `test_edges_nodeid.csv` file
"exported from the PKG run". But `export_test_set_by_nodeid` is **defined at
`utils.py:558` and called nowhere**, neither by `create_split` nor by the scripts.
PKG-U therefore cannot be run as is. `train_pkg.py` is self-contained.

**2. The PrimeKG data downloads by itself.**
`TxData.__init__` fetches `kg.csv`, `node.csv` and `edges.csv` from Harvard
Dataverse, and keeps files already present. The `kg.csv` in `$CAGNN_BASE/primekg/`
is the same one (datafile 7144484): copying it avoids a download.

**3. The "updated" PKG-U graph is not published.**
`TxData.__init__` unconditionally downloads the original PrimeKG. Pointing
`--data_path` at an empty folder for PKG-U would therefore install the original
graph there, not the updated one. The latter must be provided as a `kg.csv` already
in place, and it is nowhere in the repository.

## Why two steps

`prepare_split` builds `kg_directed.csv` and then the split, two operations that the
code announces as "takes several minutes", **on CPU**. Doing them inside the GPU job
would mean paying for an L40S to preprocess and would pollute the measurement.
`prep_cpu.py` does them first and caches them; the GPU job then prints
`Splits detected... Loading splits....` and goes straight to pretraining.

`prep_cpu.py` also calls `export_test_set_by_nodeid`, which fills the gap of point 1
and makes a PKG-U run possible later.

## Order of operations

```
# 1. repository and folders
mkdir -p $CAGNN_ROOT/{kg1,runs,logs}
git clone https://github.com/OHPENLab/CellAwareGNN $CAGNN_ROOT/CellAwareGNN
cp $CAGNN_BASE/primekg/kg.csv $CAGNN_ROOT/kg1/

# 2. environment: the `protscape` conda env is enough (checked on 2026-12-08:
#    torch 2.4.0, dgl 2.4.0+cu124, CUDA 12.4 on L40S). Only one dependency is
#    missing; install it without its own dependencies so nothing gets upgraded:
pip install --no-deps goatools

# 3. CPU preparation (login node or short CPU job)
python -I prep_cpu.py --repo $CAGNN_ROOT/CellAwareGNN \
                      --data_path $CAGNN_ROOT/kg1 --seed 1

# 4. timed run
sbatch run_timing.sbatch
```

## What to read in the log

Three intervals, taken from the timestamps:

| From | To | What it measures |
|---|---|---|
| `Creating DGL graph....` | `Starting pretraining...` | DGL graph construction **and** the disease similarity matrix |
| `Starting pretraining...` | `Starting finetuning...` | **2 pretraining epochs, the presumed dominant item** |
| `Starting finetuning...` | `Evaluating on test set...` | 500 full-graph finetuning epochs |

One cost was not foreseen in Table 11 of the project report: `model_initialize`
builds `sim_all_etypes`, a cosine similarity between **all** diseases from binary
neighbourhood indicator vectors, a square matrix over ~17,000 diseases with profiles
of several tens of thousands of dimensions. That is the second interval of the table
above. If memory is exceeded, it is there, and 32 G may not be enough.

The real unknown on the compute side is the third one: the full-neighbourhood sampler
over two hops can blow up the subgraph around very high degree nodes. It is the only
reason why the estimate in the report (Table 11) is given as an order of magnitude
and not as a number.

## Points to watch

- **`dgl`**: the code uses `dgl.dataloading.as_edge_prediction_sampler` and
  `dgl.dataloading.DataLoader`, hence DGL ≥ 1.0. The `protscape` environment
  provides **DGL 2.4**, one major version above what the code targets: the three
  APIs import and a heterograph runs on GPU, but a runtime break is still possible.
  The timestamped log will say where.
- **`goatools`**: missing from the environment, and missing from my first dependency
  list: I had only collected the imports of the main files, not those of
  `txgnn/data_splits/`. The code uses only two pure-Python modules of it,
  `godag.obo_optional_attributes` and `godag.typedef`, imported when the module
  loads and therefore required even if the `disease_stratified` split does not use
  them. `--no-deps` prevents pip from upgrading `numpy` or `scipy` and breaking torch.
- **No `requirements.txt`** is provided by the repository: any dependency list is
  rebuilt from the imports and may therefore be incomplete.
- **Name of `kg.csv`**: `TxData` looks for that exact name. Under another name it
  downloads the gigabyte again from Dataverse without saying anything. `node.csv`
  and `edges.csv` will be downloaded anyway if absent.
- **Name of the split folder**: with `--test_size 0.3`, `prepare_split` writes into
  `disease_stratified_1_frac0.3`, whereas the example in the `train_pkg_u.py` README
  shows `disease_stratified_{seed}` without suffix. `prep_cpu.py` reproduces the exact
  rule and prints the path to reuse.
- **Account and partition**: `cs-433` and `l40s` are taken from the `Sinteract` of
  step 02 of the journal. To check before submitting.
- **`prep_cpu.py` stays outside the clone**: it receives the repository through
  `--repo` and adds it to the import path, so nothing to copy again after a `git pull`.
- **4 h requested**: a margin for a measurement, not an estimate. If pretraining
  runs over, the timestamped log will say exactly where the time went.

## Record of the reference run: job 5236879, 8 Dec 2026

TxGNN on PrimeKG, seed 1, `--epochs 500 --test_size 0.3`, L40S.

| Item | Measurement |
|---|---|
| Preparation (graph, split, profiles) | ≈ 2 min, of which 9 s for `sim_all_etypes` |
| Pretraining, 2 epochs = 10,280 steps | 55 min 42 (0.325 s/step) |
| Finetuning, 500 epochs | 2–3 min (≈ 0.25 s/epoch) |
| Per-disease evaluation, 3 relations | ≈ 12 min |
| **Total wall time** | **1 h 14 min 32** |
| Memory | 11.85 GB / 32 requested (37 %) |
| CPU | 67.7 % efficiency on 8 cores |

Result: `Testing Micro AUPRC 0.7771` (AUROC 0.7962; macro AUPRC 0.7489).
Published for TxGNN/PrimeKG: 0.7990 [0.7904 – 0.8075]. **Outside the CI, −2.2 points.**

Per-disease evaluation (chance level 0.0071): contraindication 0.0846 (1,084 diseases),
indication 0.0517 (1,165), off-label use 0.0586 (540).

### Two corrections to earlier assumptions

1. **Pretraining cannot be shared between seeds.** The pretraining graph comes from
   `df_train`, hence from the split, hence from the seed; and it takes the node
   features as input, hence depends on the arm. Each (arm, seed) pair pays its own
   55 min: 15 pretrainings, not 3. That is ≈ 18 h 30 in series.
2. **`train_pkg.py` never reloads an existing pretraining.** It always calls
   `model.pretrain(...)` and only calls `load_pretrained` after finetuning, for the
   evaluation (l. 105). Restarting the script pays for pretraining again.

### What the script writes, and what it does not

Written: `pretrain/{model.pt, best_model.pt, checkpoint.pt, node_embs.pt, config.pkl}`,
`finetune/{model.pt, node_embs.pt, config.pkl}` (best validation weights, through
`best_model = deepcopy(model)` at each improved validation, TxGNN.py:312),
and `test_set`, an 812 MB pickle of the per-disease evaluation, without extension.

**Not written**: the `Testing Micro AUPRC`, the per-relation AUPRCs, the per-epoch losses.
All of these exist only in the SLURM log. The log *is* the result; `/scratch` can be purged.

### Two evaluation regimes, a factor of 70 between their chance levels

- `finetune` → balanced test, 1 negative per positive, chance = 0.50. This is the regime
  of the published 0.8264.
- `eval_disease_centric` → 8.83 positives for 1,234.85 negatives per disease, prevalence
  0.71 %, chance = 0.0071.

A "0.83" and a "0.08" can describe the same model. Always state the protocol.
