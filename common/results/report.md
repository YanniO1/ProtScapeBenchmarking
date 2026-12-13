# Results: every number, and the file it comes from

Two parts, one per model: **[1 · TxGNN](#1--txgnn)** and **[2 · CellAwareGNN](#2--cellawaregnn)**.
Each section gives the raw per-arm (or per-seed) values first, then the comparisons computed from them,
then the file that produced them. The full file list is in [§3 Provenance](#3--provenance).

**Metric.** Unless a table says otherwise, the number is the AUPRC of the **disease → drug** direction
(`rev`), computed disease by disease then averaged, which is the number CellAwareGNN's table reports.
`fwd` is the drug → disease direction of the same scoring run.

**Intervals.** Graph arms have five seeds; the seeds vary training, validation, negatives and
initialisation, **never the test edges** (one test set for all five seeds), so the over-seed intervals
understate the real variability. Two intervals are reported and they answer different questions:

- *over diseases*: bootstrap over the 1,165 scored diseases, seeds averaged — how precisely the gain is
  known **for these trained models**.
- *over seeds*: Student t interval on the five per-seed mean differences — whether the gain **survives
  retraining**. This is the one comparable to the published half-width of 0.0086.

**Paths.** Files under `common/results/` are in this repository. Everything else is written on the
cluster under `$CAGNN_ROOT` (`/scratch/jaidi/cagnn` as run) and is not tracked here: data, runs and logs
are excluded by `.gitignore`.

---

# 1 · TxGNN

## 1.1 Baseline reproduction and diagnostic runs

Raw test metrics as the upstream repository prints them (micro/macro over the six relation types).
These are **not** the paper metric of §1.2; they are the repository's own test block.

| label | job | split | `CAGNN_EXCLUDE_REV` | best val macro AUROC | test loss | micro AUROC | micro AUPRC | macro AUROC | macro AUPRC |
|---|---|---|---|---|---|---|---|---|---|
| base | 5236879 | disease_stratified | — | 0.8215 | 0.6064 | 0.7962 | 0.7771 | 0.7707 | 0.7489 |
| exclrev | 5241984 | disease_stratified | 1 | 0.8290 | 0.5986 | 0.7995 | 0.7822 | 0.7789 | 0.7580 |
| frac05 | 5238622 | disease_stratified | — | 0.8723 | 0.6300 | 0.7932 | 0.7781 | 0.7876 | 0.7709 |
| nopre | 5238166 | disease_stratified | — | 0.7152 | 0.6621 | 0.7223 | 0.7014 | 0.6768 | 0.6502 |
| nopre | 5238247 | disease_stratified | — | 0.7189 | 0.6629 | 0.7246 | 0.7038 | 0.6802 | 0.6543 |
| **reimport** | 5243225 | pregenerated_test | 1 | 0.8364 | 0.5702 | 0.8152 | 0.7976 | 0.8013 | 0.7774 |
| timing | — | disease_stratified | — | 0.5094 | 0.7287 | 0.5182 | 0.5195 | 0.5035 | 0.5061 |

What each label is: `base` = the repository's own split, `--test_size 0.3`, pretraining on (2 epochs,
steps 0 and 1); `exclrev` = the same with `CAGNN_EXCLUDE_REV=1`; `frac05` = `--test_size 0.05`, so its
level is not comparable to the others; `nopre` = `train_pkg_nopre.py`, no pretraining at all;
**`reimport` = arm A, seed 1**, the test set exported by the authors re-imported, reverse edges excluded;
`timing` stopped at finetuning epoch 0 of 500 (a cost measurement, not a result). Three runs in
`runs.csv` were cancelled with no test metric (`frac05` 5238167 and 5238248, `nopre` 5238621).

Per-relation AUPRC of the same runs:

| label | job | drug→contraindication | drug→indication | drug→off-label | disease→contraindication | disease→indication | disease→off-label |
|---|---|---|---|---|---|---|---|
| base | 5236879 | 0.8330 | 0.7823 | 0.6881 | 0.7248 | 0.7629 | 0.7024 |
| exclrev | 5241984 | 0.8343 | 0.7913 | 0.7028 | 0.7262 | 0.7771 | 0.7163 |
| frac05 | 5238622 | 0.8010 | 0.7899 | 0.7525 | 0.7259 | 0.8166 | 0.7396 |
| nopre | 5238166 | 0.7950 | 0.6751 | 0.5662 | 0.6478 | 0.6534 | 0.5634 |
| nopre | 5238247 | 0.7953 | 0.6841 | 0.5688 | 0.6492 | 0.6619 | 0.5666 |
| reimport | 5243225 | 0.8474 | 0.8048 | 0.7274 | 0.7442 | 0.7935 | 0.7473 |

Comparisons read off these rows (micro AUPRC):

| comparison | value | how |
|---|---|---|
| pretraining (2 epochs) | **+0.0745** | base 0.7771 − mean of the two `nopre` runs (0.7014, 0.7038) |
| excluding reverse edges at pretraining | **+0.0051** | exclrev 0.7822 − base 0.7771 |
| run-to-run noise at a fixed seed | **0.0024** | the two complete `nopre` duplicates, 0.7014 vs 0.7038 |

That last line fixes the resolution of every comparison below: anything under ~0.0024 is run noise.

Source: [`common/results/runs.csv`](runs.csv) and the logs it indexes, in
[`common/results/logs/`](logs/): `base_5236879.log`, `exclrev_5241984.log`, `frac05_5238{167,248,622}.log`,
`nopre_5238{166,247,621}.log`, `reimport_5243225.log`, `timing.log`.

## 1.2 The graph arms (paper metric, 1,165 diseases, five seeds)

What each arm changes — only the features of the `gene/protein` nodes; the model, the graph and the split
are identical across arms:

| arm | `gene/protein` node features |
|---|---|
| A | frozen Xavier = TxGNN as it ships |
| B | the ProtScape mean, scrambled between genes |
| C | the ProtScape mean (blind to cell contexts) |
| D | the bags of 207 contexts + a new trained attention (53,248 parameters) |
| E | the same bags, scrambled between genes, same attention |
| F | one constant vector (null control) |
| G | (Xavier + mean)/√2 |
| J | the mean injected in a hidden layer through a learned projection |
| K | J with the scrambled mean |
| RANDOM | scores drawn at random (one draw, no model) |

Injection coverage, identical in every arm: ProtScape matches **14,782** of PrimeKG's **27,610**
`gene/protein` nodes (53.5 %), 0 unmatched, 0 ambiguous; the remaining **12,828** keep Xavier.
Feature build: 207 contexts, 14,782 genes, bag median 70 contexts, max 181, 20 genes with a single
context; the projected mean matrix is (14,782, 100) with standard deviation 0.008486, matching the Xavier
target 0.008486.
Source: `logs/features_5247103.log`, and the `[match]` / `[inject]` lines of each arm log.

### 1.2.1 Raw, disease → drug (`rev`)

| arm | AUPRC mean | sd | per seed (1 · 2 · 3 · 4 · 5) |
|---|---|---|---|
| A | **0.7978** | 0.0057 | 0.8061 · 0.7989 · 0.7993 · 0.7928 · 0.7921 |
| B | 0.8012 | 0.0047 | 0.8053 · 0.8070 · 0.8000 · 0.7971 · 0.7967 |
| C | **0.8063** | 0.0037 | 0.8043 · 0.8092 · 0.8110 · 0.8045 · 0.8022 |
| D | 0.8035 | 0.0031 | 0.8075 · 0.8030 · 0.8050 · 0.7992 · 0.8028 |
| E | 0.7947 | 0.0067 | 0.8028 · 0.7954 · 0.7843 · 0.7947 · 0.7965 |
| F | 0.7983 | 0.0048 | — |
| G | 0.8023 | 0.0039 | — |
| J | 0.8062 | 0.0054 | 0.8057 · 0.8043 · 0.8018 · 0.8036 · 0.8156 |
| K | 0.7991 | 0.0068 | 0.8033 · 0.7887 · 0.7957 · 0.8049 · 0.8030 |
| RANDOM | 0.6923 | — | one draw |

**Reproduction.** Arm A = 0.7978 ± 0.0057 against **0.7990 published**: a gap of **0.0012**.

### 1.2.2 The other metrics of the same scoring run

Disease → drug (`rev`), mean ± sd over the five seeds:

| arm | AUPRC | AP@5 | AP@10 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| A | 0.7978 ± 0.0057 | 0.7749 ± 0.0068 | 0.7898 ± 0.0057 | 0.8963 ± 0.0029 | 0.9705 ± 0.0007 | 0.8457 ± 0.0072 |
| B | 0.8012 ± 0.0047 | 0.7786 ± 0.0061 | 0.7934 ± 0.0050 | 0.8965 ± 0.0030 | 0.9707 ± 0.0013 | 0.8495 ± 0.0063 |
| C | 0.8063 ± 0.0037 | 0.7841 ± 0.0047 | 0.7989 ± 0.0036 | 0.8977 ± 0.0018 | 0.9716 ± 0.0006 | 0.8540 ± 0.0061 |
| D | 0.8035 ± 0.0031 | 0.7809 ± 0.0039 | 0.7956 ± 0.0033 | 0.8975 ± 0.0021 | 0.9709 ± 0.0011 | 0.8506 ± 0.0041 |
| E | 0.7947 ± 0.0067 | 0.7713 ± 0.0083 | 0.7863 ± 0.0075 | 0.8953 ± 0.0020 | 0.9698 ± 0.0016 | 0.8416 ± 0.0049 |
| F | 0.7983 ± 0.0048 | 0.7756 ± 0.0048 | 0.7903 ± 0.0047 | 0.8959 ± 0.0018 | 0.9702 ± 0.0008 | 0.8466 ± 0.0057 |
| G | 0.8023 ± 0.0039 | 0.7796 ± 0.0053 | 0.7950 ± 0.0043 | 0.8970 ± 0.0027 | 0.9717 ± 0.0007 | 0.8498 ± 0.0045 |
| J | 0.8062 ± 0.0054 | 0.7825 ± 0.0069 | 0.7992 ± 0.0058 | 0.9036 ± 0.0028 | 0.9743 ± 0.0009 | 0.8405 ± 0.0060 |
| K | 0.7991 ± 0.0068 | 0.7748 ± 0.0084 | 0.7915 ± 0.0072 | 0.9005 ± 0.0019 | 0.9726 ± 0.0008 | 0.8389 ± 0.0079 |
| RANDOM | 0.6923 | 0.6306 | 0.6702 | 0.8460 | 0.9504 | 0.7314 |

Drug → disease (`fwd`) of the same runs, AUPRC mean ± sd: A 0.7709 ± 0.0054, B 0.7725 ± 0.0064,
C 0.7761 ± 0.0047, D 0.7741 ± 0.0033, E 0.7663 ± 0.0068, F 0.7674 ± 0.0073, G 0.7720 ± 0.0063,
J 0.7816 ± 0.0044, K 0.7745 ± 0.0048. The remaining `fwd` columns are in the same file.

Source: `$CAGNN_ROOT/diagnostic/paper_metric/summary.csv`, written by
[`common/scripts/eval_paper_metric.py`](../scripts/eval_paper_metric.py) from the per-disease rows
`rows_seed{1..5}.csv`; scoring logs `diagnostic/paper_metric/eval_1_5309852.log` and
`eval_{2,3,4,5}_5309855.log`. `summary.csv` prints `n_diseases = 2330`; the rows hold **1,165** distinct
diseases (seed 1's rows are each present twice, which does not affect the means). Training logs: one per
arm and seed, `logs/arm_<task>_<job>.log` — see the map in [§3](#3--provenance).

### 1.2.3 Comparisons, paired on the disease

Every contrast is a paired difference on the 1,165 diseases, then averaged.

| contrast | what it isolates | over diseases | over seeds | diseases up | per seed (1 · 2 · 3 · 4 · 5) |
|---|---|---|---|---|---|
| **C − A** | ProtScape mean against Xavier | +0.0084 [+0.0062, +0.0107] | **+0.0084 [+0.0013, +0.0155]** | 605 / 1165 | −0.0018 · +0.0103 · +0.0117 · +0.0117 · +0.0101 |
| C − B | the biological content alone | +0.0050 [+0.0028, +0.0073] | +0.0050 [−0.0007, +0.0108] | 561 / 1165 | −0.0010 · +0.0023 · +0.0110 · +0.0074 · +0.0055 |
| B − A | the distribution of the numbers alone | +0.0034 [+0.0018, +0.0049] | +0.0034 [−0.0010, +0.0077] | 523 / 1165 | −0.0008 · +0.0081 · +0.0007 · +0.0043 · +0.0046 |
| D − C | attention over contexts against their mean | −0.0027 [−0.0051, −0.0004] | −0.0027 [−0.0082, +0.0027] | 462 / 1165 | +0.0032 · −0.0062 · −0.0060 · −0.0054 · +0.0006 |
| **D − E** | the content of the bags, at equal capacity | +0.0088 [+0.0068, +0.0109] | **+0.0088 [+0.0004, +0.0172]** | 620 / 1165 | +0.0047 · +0.0076 · +0.0207 · +0.0045 · +0.0064 |
| J − K | the trainable capacity of the hidden injection | +0.0071 [+0.0038, +0.0104] | +0.0071 [−0.0017, +0.0158] | 603 / 1165 | +0.0024 · +0.0156 · +0.0061 · −0.0014 · +0.0126 |
| G − A | a softer injection | +0.0044 [+0.0027, +0.0062] | +0.0044 [−0.0000, +0.0089] | 562 / 1165 | −0.0004 · +0.0074 · +0.0027 · +0.0040 · +0.0085 |
| F − A | the null control | +0.0005 [−0.0016, +0.0026] | +0.0005 [−0.0019, +0.0029] | 466 / 1165 | −0.0019 · −0.0003 · +0.0023 · −0.0001 · +0.0025 |
| J − A | the hidden injection against the reference | +0.0083 [+0.0043, +0.0125] | +0.0083 [−0.0033, +0.0200] | 584 / 1165 | −0.0004 · +0.0054 · +0.0025 · +0.0107 · +0.0235 |

**Two contrasts have an over-seed interval clear of zero: C − A (+0.0084) and D − E (+0.0088)** — and of
those two, only **D − E** keeps the same sign on all five seeds; C − A is negative on seed 1 (−0.0018).
Every other contrast in the table changes sign between seeds. Held-out drugs per disease on this split:
median 1, mean 2.82, max 34.

Source: `$CAGNN_ROOT/diagnostic/paper_metric/paired_intervals.txt`, written by
[`common/paired.py`](../paired.py) (1,234,900 rows read, 1,048,500 after dropping re-written duplicates;
it re-derives every arm mean from the rows and checks them against `summary.csv`, all nine matching to
±0.0000).

## 1.3 Light route, drug level: ProtScape on TxGNN's task (258 diseases)

No graph. A drug is the bag of its (target protein, cell context) pairs — at most **828** instances,
median **126**; one ABMIL is trained per disease. Context vectors are compressed 1,536 → 128 by a fixed
Gaussian sketch, the same sketch in every arm. Coverage: 1,185 diseases have an indication in the split,
**258** have enough known drugs (≥5 train, ≥2 test) and are evaluated, **927** are skipped. ProtScape
vectors cover 2,793 of 3,094 linked proteins; 5,534 drugs have at least one described target; 2,289
indication edges are dropped because the drug has no described target. The `seqm` arm's bag is the
targets alone: at most 4 instances, median 1.

Raw, AUPRC per disease, mean over the 258 diseases [95 % bootstrap CI over diseases]:

| arm | what it is | AUPRC |
|---|---|---|
| `seq` | ESM-2 alone, its own target selection | 0.8606 [0.8484, 0.8728] |
| `seqm` | ESM-2 alone, **matched** to ProtScape's target selection | 0.8755 [0.8620, 0.8881] |
| `ps` | ProtScape alone | 0.8640 [0.8500, 0.8776] |
| `psseq` | ProtScape + ESM-2 | 0.8887 [0.8747, 0.9020] |
| `scram` | ProtScape scrambled between genes + ESM-2 | 0.8680 [0.8532, 0.8824] |
| `ridge` | kernel ridge on the averaged contexts, no attention | 0.9235 [0.9129, 0.9337] |

Comparisons, paired on the disease:

| contrast | AUPRC difference | diseases up |
|---|---|---|
| **ProtScape + ESM-2 − its scrambled copy** (`psseq − scram`) | **+0.0207 [+0.0100, +0.0313]** | 141 / 258 |
| **ProtScape + ESM-2 − ESM-2 alone, matched** (`psseq − seqm`) | **+0.0132 [+0.0034, +0.0229]** | 124 / 258 |
| ProtScape alone − ESM-2 alone, matched (`ps − seqm`) | −0.0115 [−0.0234, +0.0007] | 95 / 258 |
| matched − unmatched sequence arm, construction effect only (`seqm − seq`) | +0.0150 [+0.0034, +0.0262] | 140 / 258 |
| ABMIL − ridge on the same information (`psseq − ridge`) | −0.0348 [−0.0455, −0.0248] | 63 / 258 |

The absolute level (~0.89) is inflated: the test negatives were seen as zeros during training. The
contrasts share that defect, so they are the numbers to read. `seq` is not a clean baseline for `psseq`
(different target selection, no drug-level ESM-2 term) — `seqm` is; the fourth row measures exactly that
construction difference. One split and one seed, so there is no over-retraining interval here.

Source: per-disease rows `$CAGNN_ROOT/why/drug4/{seq,seqm,ps,psseq,scram,ridge}_{0..3}.csv`, read by
[`TxGNN/cmp4.py`](../../TxGNN/cmp4.py). Run logs: `logs/drug4_5286098_{0..3}.log` (`seq`),
`5286099` (`ps`), `5286100` (`psseq`), `5286101` (`scram`), `5286102` (`ridge`),
`logs/drug4fix_5309990_{0..3}.log` (`seqm`; the first attempt `drug4fix_5309971_*` died on the
environment). These tables were recomputed from those CSVs on 2026-12-13 and reproduce the values above
exactly.

## 1.4 Light route, kernel regression at drug level (39 diseases, fair exam)

A second, stricter exam: the wrong drugs are **as popular as** the right ones. 6,148 drugs, 2,793
proteins, 42 diseases examined, 39 with a valid paired contrast; 1,232 drugs treat at least one disease.
λ = 1 (λ = 10 is in the same log).

Raw, mean [95 % CI over diseases], with the Parkinson column and the scrambled control the log prints:

| scorer | AUROC | AUPRC | R-precision | Parkinson (AUROC) |
|---|---|---|---|---|
| popularity | 0.597 [0.556, 0.638] | 0.742 [0.712, 0.770] | 0.593 [0.556, 0.629] | 0.387 |
| name tags | 0.830 [0.798, 0.859] | 0.896 [0.878, 0.913] | 0.811 [0.780, 0.839] | 0.835 |
| sequence (ESM-2) | 0.826 [0.804, 0.848] | 0.890 [0.877, 0.903] | 0.803 [0.780, 0.825] | 0.822 |
| ProtScape | 0.826 [0.804, 0.850] | 0.892 [0.879, 0.906] | 0.804 [0.783, 0.827] | 0.845 |
| **sequence + ProtScape** | **0.836 [0.815, 0.858]** | 0.898 [0.886, 0.911] | 0.815 [0.794, 0.836] | 0.864 |
| its scrambled copy | 0.819 (best of 19 draws 0.831; beaten 19 / 19) | 0.890 | 0.798 | — |
| tags + sequence | 0.843 [0.820, 0.865] | 0.903 [0.890, 0.916] | 0.822 [0.799, 0.844] | 0.867 |
| tags + sequence + ProtScape | 0.839 [0.817, 0.861] | 0.900 [0.888, 0.913] | 0.818 [0.797, 0.840] | 0.873 |
| popularity + tags + sequence | 0.839 [0.812, 0.865] | 0.903 [0.887, 0.918] | 0.817 [0.788, 0.844] | 0.842 |
| popularity + tags + sequence + ProtScape | 0.838 [0.811, 0.864] | 0.901 [0.885, 0.916] | 0.814 [0.785, 0.841] | 0.872 |

Comparisons (AUROC, λ = 1, fair exam):

| contrast | difference | diseases up |
|---|---|---|
| **sequence + ProtScape − sequence** | **+0.010 [+0.001, +0.018]** | 24 / 39 |
| **sequence + ProtScape − its scrambled copy** | **+0.017 [+0.006, +0.029]** | 27 / 39 |
| tags + seq + ProtScape − tags + seq | −0.004 [−0.010, +0.002] | 16 / 39 |
| tags + seq + ProtScape − scrambled | +0.013 [+0.004, +0.024] | 25 / 39 |
| popularity + … + ProtScape − popularity + … | −0.001 [−0.007, +0.005] | 18 / 39 |
| popularity + … + ProtScape − scrambled | +0.009 [+0.002, +0.018] | 24 / 39 |
| ProtScape alone − sequence | +0.000 [−0.015, +0.014] | 21 / 39 |

**Once drug-name tags are in the model, ProtScape's gain disappears (−0.004).** The same log holds three
further blocks of the same shape: AUPRC and R-precision contrasts at λ = 1 (headline
`sequence + ProtScape − sequence`: +0.008 [+0.003, +0.014] and +0.012 [+0.003, +0.022]); the λ = 10 grid
(+0.017 [+0.008, +0.026] AUROC); and "only drugs whose targets are never seen in training" (32 diseases,
+0.020 [−0.010, +0.052] AUROC at λ = 1, +0.035 [+0.001, +0.067] against the scrambled copy).

Source: `logs/drug2_5279323.log`, from [`TxGNN/drug2.py`](../../TxGNN/drug2.py); per-disease values also
in `$CAGNN_ROOT/why/drug2.json`.

## 1.5 TxGNN on ProtScape's task (15 diseases, pooled at protein level)

A protein borrows the score of the best drug that targets it: `score(p, d) = max over targets t of p
TxGNN(t → d)`, with the mean as a variant, target edges only. No retraining: arms A and C, seeds 1–5, are
reloaded and 15 × 7,957 = 119,355 pairs are scored in one pass. Pooling reaches **23,553 of 24,093**
protein slots (97.8 %).

Because ProtScape's positive class is itself built by aggregating known drugs, and TxGNN trained on those
same indications, every table is given twice: **all** proteins, and **clean** — without the proteins
targeted by a drug that has an indication edge to the disease.

| scorer | all | clean | per seed, clean (1 · 2 · 3 · 4 · 5) |
|---|---|---|---|
| prevalence (chance) | 0.0753 | 0.0698 | — |
| drug popularity (no model) | 0.1387 | 0.1186 | one draw |
| random drug scores | 0.1474 | 0.1277 | one draw |
| **TxGNN (arm A)** | 0.1879 ± 0.0204 | **0.1508 ± 0.0186** | 0.1715 · 0.1521 · 0.1666 · 0.1330 · 0.1310 |
| **ProtScape in TxGNN (arm C)** | 0.1946 ± 0.0222 | **0.1552 ± 0.0205** | 0.1763 · 0.1705 · 0.1583 · 0.1456 · 0.1251 |
| C − A, interval over seeds | +0.0067 [−0.0127, +0.0260] | +0.0043 [−0.0099, +0.0186] | +0.0048 · +0.0185 · −0.0082 · +0.0126 · −0.0059 |

With the **mean** as the pooling rule instead of the max: A 0.0914 ± 0.0088 (all) / 0.0834 ± 0.0074
(clean), C 0.0973 ± 0.0116 / 0.0898 ± 0.0114, C − A +0.0059 [−0.0046, +0.0164] / +0.0064 [−0.0036,
+0.0164]. Pooled by the mean, TxGNN falls close to prevalence, and that column has no matched no-model
reference.

Comparisons that matter here: max-pooling already lifts chance from 0.0753 to **0.1474** for random drug
scores, so TxGNN is read against the no-model lines, not against prevalence — **+0.023 over random
scores and +0.032 over popularity**, with an sd between seeds of 0.019. Circularity costs **0.0382** of
AUPRC on average (all − clean, mean over the ten arm × seed runs, from 0.0326 to 0.0451); on Parkinson,
arm A seed 1, it is 0.646 → 0.402. **C − A is positive on average but not established: the sign changes
between seeds (3 up, 2 down).**

The 15 diseases and their size (identical across arms and seeds):

| disease | name | proteins | scored | positives | clean | clean positives |
|---|---|---|---|---|---|---|
| EFO_0003767 | inflammatory bowel disease | 1486 | 1449 | 110 | 1432 | 101 |
| EFO_0000685 | rheumatoid arthritis | 1500 | 1456 | 144 | 1377 | 122 |
| EFO_0000305 | breast carcinoma | 818 | 788 | 158 | 783 | 155 |
| EFO_1001207 | systolic heart failure | 1987 | 1950 | 52 | 1950 | 52 |
| EFO_0000571 | lung adenocarcinoma | 1490 | 1462 | 43 | 1462 | 43 |
| EFO_0000676 | psoriasis | 1403 | 1358 | 143 | 1343 | 133 |
| EFO_0001361 | pulmonary hypertension | 1809 | 1780 | 58 | 1771 | 53 |
| MONDO_0005148 | type 2 diabetes mellitus | 1566 | 1538 | 190 | 1512 | 177 |
| MONDO_0007915 | systemic lupus erythematosus | 1749 | 1699 | 101 | 1670 | 95 |
| EFO_0000274 | atopic eczema | 1760 | 1723 | 54 | 1683 | 42 |
| MONDO_0004979 | asthma | 1635 | 1602 | 102 | 1558 | 77 |
| EFO_0000341 | chronic obstructive pulmonary disease | 1809 | 1766 | 136 | 1759 | 130 |
| EFO_1001249 | non-alcoholic steatohepatitis | 1946 | 1912 | 54 | 1912 | 54 |
| EFO_0003884 | chronic kidney disease | 1656 | 1619 | 175 | 1619 | 175 |
| MONDO_0005180 | Parkinson disease | 1479 | 1451 | 101 | 1410 | 66 |

Source: these files are **in this repository**, under [`common/results/pool/`](pool/) — the raw
predictions `scores_{A,C}_{1..5}.csv.gz`, the pooled per-disease results, the two references, the
per-seed digest, and the PrimeKG join tables needed to pool them another way; see
[`pool/README.md`](pool/README.md). On the cluster they are `$CAGNN_ROOT/why/pool/pooled_scores_{A,C}_{1..5}_{max,mean}.csv`,
`pooled_{popularity,random}_max.csv`, and the per-seed digest `summary_AC.txt`, from
[`TxGNN/scripts/score_pairs.py`](../../TxGNN/scripts/score_pairs.py) and
[`TxGNN/pool_targets.py`](../../TxGNN/pool_targets.py). Scoring logs:
`logs/score_pairs_score-pairs_5309912.log` (A seed 1), `score_pairs_score-A{2,3,4,5}_53099{38,39,40,41}.log`,
`score_pairs_score-C{1,2,3,4,5}_53099{42,43,44,45,46}.log`; the first attempt,
`score_pairs_score-pairs_5309901.log`, failed on a DGL node-count error.

### Three levels of supervision on the same task

The pooled number must not be read as TxGNN losing to ProtScape's own models: those saw protein labels.

| level | scorer | AUPRC (15 diseases) | saw protein labels? |
|---|---|---|---|
| 1 | chance (prevalence) | 0.075 | — |
| 2 | popularity pooled | 0.139 | no |
| 2 | TxGNN pooled (arm A) | 0.188, clean 0.151 | no |
| 3 | ridge, ESM-2 alone | 0.606 | yes, on held-out folds |
| 3 | ridge, ProtScape mean alone | 0.513 | yes |
| 3 | ridge, ESM-2 + scrambled ProtScape | 0.570 | yes |
| 3 | ridge, ESM-2 + ProtScape | 0.661 | yes |

Level 3 is scored on held-out folds of each list, level 2 on the whole list: different proteins,
different supervision. The honest comparison is TxGNN against popularity, inside level 2.
Source: level 2 as above; level 3 from `logs/prot2_5278975.log` (§2.2).

---

# 2 · CellAwareGNN

**CellAwareGNN itself was never run.** Its graph, scPrimeKG, is not distributed, and no trained model is
either. Every number in this part is therefore one of two things: a value published by its authors, or a
measurement of the cell-context hypothesis made with ProtScape's vectors (at protein level, and inside
TxGNN). Nothing here claims to reach 0.8264.

## 2.1 The published numbers

| model | what changes | global AUPRC | autoimmune subset |
|---|---|---|---|
| TxGNN | PrimeKG as it is | 0.7990 | 0.815 |
| TxGNN-U | updated knowledge graph | 0.8156 | 0.847 |
| CellAwareGNN | + 22 cell types, + 54,670 gene–cell-type edges (+0.38 % of the graph) | 0.8264 | 0.864 |

Decomposition: **+0.0166** for the graph update (0.7990 → 0.8156) and **+0.0108** for the cell layer
(0.8156 → 0.8264), **+0.0274** in total. The half-width of their 95 % interval over five seeds is
**0.0086**, so the cell-layer gain is of the same order as their own noise and the TxGNN-U and
CellAwareGNN intervals overlap.

ProtScape's own published task numbers (15 diseases, therapeutic-target prediction, AUPRC ×100):
ESM-2 alone 55.2, context mean 57.3, attention 66.7, ProtScape 68.5.

Source: the CellAwareGNN paper's table and the ProtScape preprint — **not** a log of ours. These three
values are also hard-coded as the reference line in [`common/paired.py`](../paired.py) and
[`TxGNN/cmp4.py`](../../TxGNN/cmp4.py), where they print beside our arm means.

## 2.2 Does cell context help, at protein level? (15 diseases, kernel ridge)

207 contexts, 2,104 proteins with sequence vectors. The question is not "do ProtScape's vectors help" but
"does their **cell structure** help", which is CellAwareGNN's own hypothesis.

Raw, λ = 1, mean [95 % CI over the 15 diseases]:

| scorer | AUROC | AUROC matched | AUPRC | top-10 % share |
|---|---|---|---|---|
| sequence | 0.874 [0.859, 0.889] | 0.877 [0.859, 0.895] | 0.606 [0.564, 0.647] | 0.655 [0.593, 0.718] |
| mean | 0.842 [0.821, 0.864] | 0.864 [0.831, 0.895] | 0.513 [0.437, 0.585] | 0.537 [0.481, 0.601] |
| **mean + sequence** | **0.886 [0.869, 0.905]** | 0.896 [0.872, 0.919] | **0.661 [0.612, 0.708]** | 0.673 [0.611, 0.737] |
| mean, cell offset kept | 0.843 [0.821, 0.865] | 0.864 [0.832, 0.896] | 0.513 [0.438, 0.585] | 0.538 [0.483, 0.602] |
| mean, cell offset kept + sequence | 0.886 [0.869, 0.905] | 0.896 [0.872, 0.919] | 0.661 [0.612, 0.708] | 0.674 [0.612, 0.739] |
| scrambled mean + sequence | 0.857 [0.841, 0.875] | 0.860 [0.842, 0.880] | 0.570 [0.527, 0.611] | 0.621 [0.558, 0.687] |

Comparisons, λ = 1:

| contrast | AUROC | AUPRC | diseases up (AUPRC) |
|---|---|---|---|
| **mean + sequence − sequence** | +0.013 [+0.006, +0.019] | **+0.055 [+0.034, +0.080]** | 14 / 15 |
| **mean + sequence − its scrambled copy** | +0.029 [+0.022, +0.036] | **+0.091 [+0.070, +0.113]** | 15 / 15 |
| mean − sequence | −0.031 [−0.046, −0.018] | −0.094 [−0.148, −0.040] | 3 / 15 |
| **keeping each cell's own offset − centring it** | +0.000 [+0.000, +0.000] | **+0.000 [−0.000, +0.000]** | 8 / 15 |

At λ = 10 the same contrasts give +0.017 [+0.009, +0.025] and +0.040 [+0.031, +0.050] in AUROC,
+0.102 [+0.072, +0.139] and +0.146 [+0.120, +0.179] in AUPRC, and the cell offset again +0.000.

The attention network over the contexts, against the same information:

| scorer | AUROC | AUROC matched | AUPRC | top-10 % share |
|---|---|---|---|---|
| sequence (same trainer) | 0.833 [0.817, 0.850] | 0.829 [0.810, 0.849] | 0.428 [0.373, 0.482] | 0.536 [0.476, 0.600] |
| contexts | 0.827 [0.808, 0.849] | 0.851 [0.817, 0.884] | 0.485 [0.402, 0.563] | 0.553 [0.500, 0.613] |
| contexts + sequence | 0.841 [0.823, 0.860] | 0.861 [0.832, 0.889] | 0.512 [0.436, 0.583] | 0.568 [0.514, 0.628] |
| scrambled contexts + sequence | 0.741 [0.720, 0.762] | 0.734 [0.711, 0.754] | 0.255 [0.204, 0.307] | 0.370 [0.325, 0.420] |

| contrast | AUROC | AUPRC | diseases up (AUPRC) |
|---|---|---|---|
| contexts + seq − sequence (same trainer) | +0.008 [−0.008, +0.023] | +0.084 [+0.027, +0.150] | 10 / 15 |
| contexts + seq − scrambled contexts + seq | +0.100 [+0.080, +0.120] | +0.258 [+0.203, +0.316] | 15 / 15 |
| contexts alone − sequence | −0.006 [−0.025, +0.012] | +0.057 [−0.008, +0.130] | 8 / 15 |
| **attention network − kernel mean** | −0.045 [−0.057, −0.034] | **−0.149 [−0.188, −0.114]** | 0 / 15 |

**Summary of this section: ProtScape's vectors add to the sequence (+0.055 AUPRC) and beat their
scrambled copy on 15 diseases out of 15 (+0.091), but keeping each cell's own offset instead of centring
it changes nothing (+0.000), and the attention over the 207 contexts loses to their plain mean (−0.149).**
That last line says our attention loses to ridge, not that attention cannot help: it is untested here,
not refuted.

Per disease, AUPRC, λ = 1:

| disease | targets | sequence | mean + seq | net, seq | net, contexts + seq |
|---|---|---|---|---|---|
| EFO_0003767 | 126 | 0.593 | 0.620 | 0.373 | 0.409 |
| EFO_0000685 | 173 | 0.602 | 0.608 | 0.456 | 0.478 |
| EFO_0000305 | 176 | 0.745 | 0.807 | 0.623 | 0.717 |
| EFO_1001207 | 59 | 0.663 | 0.845 | 0.360 | 0.780 |
| EFO_0000571 | 52 | 0.622 | 0.666 | 0.537 | 0.534 |
| EFO_0000676 | 170 | 0.632 | 0.709 | 0.407 | 0.644 |
| EFO_0001361 | 63 | 0.512 | 0.554 | 0.256 | 0.240 |
| MONDO_0005148 | 202 | 0.646 | 0.705 | 0.487 | 0.626 |
| MONDO_0007915 | 126 | 0.572 | 0.669 | 0.397 | 0.559 |
| EFO_0000274 | 64 | 0.429 | 0.458 | 0.231 | 0.261 |
| MONDO_0004979 | 112 | 0.577 | 0.571 | 0.396 | 0.383 |
| EFO_0000341 | 154 | 0.516 | 0.622 | 0.362 | 0.510 |
| EFO_1001249 | 62 | 0.727 | 0.745 | 0.545 | 0.493 |
| EFO_0003884 | 190 | 0.574 | 0.632 | 0.428 | 0.533 |
| MONDO_0005180 | 107 | 0.682 | 0.708 | 0.561 | 0.520 |

Target share per disease ranges from 3.0 % (EFO_1001207, 59 of 1,987) to 21.5 % (EFO_0000305, 176 of 818),
which is the chance level of each row.

Source: `logs/prot2_5278975.log`, from [`CellAwareGNN/prot2.py`](../../CellAwareGNN/prot2.py);
per-disease values also in `$CAGNN_ROOT/why/prot2.json`. Context choice: `CellAwareGNN/prot.py`,
`CellAwareGNN/ctx.py`, `why/{prot,ctx}.json`.

## 2.3 CellAwareGNN on ProtScape's task

**Not done — no number exists.** The pipeline of §1.5 is model-agnostic (`score_pairs.py` reloads any
saved model, weights and node features; `pool_targets.py` pools and scores it), so a CellAwareGNN trained
on scPrimeKG would pass through it unchanged. What is missing is the graph.

## 2.4 The cell hypothesis read inside the graph (five seeds)

Of the nine arms, only D sees the cells separately, and it has two neighbouring controls, C (their mean)
and E (the same bags, scrambled). These three contrasts, repeated from §1.2.3 with their per-seed values:

| contrast | over seeds | per seed (1 · 2 · 3 · 4 · 5) | reading |
|---|---|---|---|
| **D − C**: bags + attention against their mean | **−0.0027 [−0.0082, +0.0027]** | +0.0032 · −0.0062 · −0.0060 · −0.0054 · +0.0006 | the direct cell test — **not established**, sign varies |
| D − E: the bags against the same bags scrambled | +0.0088 [+0.0004, +0.0172] | +0.0047 · +0.0076 · +0.0207 · +0.0045 · +0.0064 | content of the bags, at equal capacity — thin |
| C − B: the mean against its scrambled copy | +0.0050 [−0.0007, +0.0108] | −0.0010 · +0.0023 · +0.0110 · +0.0074 · +0.0055 | content without attention — not established |

Scrambling the bags between genes destroys the protein's identity as well as the cell structure, so
D − E is the attention-equipped counterpart of C − B, not a test of the cell. The test of the cell is
D − C, and −0.0027 cannot separate two explanations: either cell context adds nothing, or training a new
53,248-parameter module inside a pretrained model costs more than it returns. **The control that would
separate them — scrambling the contexts inside each gene, keeping protein identity — was never built or
run.** Note also that E (0.7947) falls below the reference A (0.7978), so part of D − E is "wrong content
does harm".

Source: as §1.2.3 — `diagnostic/paper_metric/paired_intervals.txt`, `summary.csv`; arm definitions in
[`common/src/protscape_cagnn/runner/arms.py`](../src/protscape_cagnn/runner/arms.py), the attention module
in [`common/src/protscape_cagnn/injection/abmil.py`](../src/protscape_cagnn/injection/abmil.py).

## 2.5 Our increments beside theirs

| increment | value | interval | basis |
|---|---|---|---|
| published: graph update (TxGNN → TxGNN-U) | +0.0166 | half-width 0.0086 | their five seeds |
| published: cell layer (TxGNN-U → CellAwareGNN) | +0.0108 | half-width 0.0086 | their five seeds |
| published: total (TxGNN → CellAwareGNN) | +0.0274 | half-width 0.0086 | their five seeds |
| ours, graph: ProtScape mean against Xavier (C − A) | +0.0084 | [+0.0013, +0.0155] | our five seeds |
| ours, graph: bags against scrambled bags (D − E) | +0.0088 | [+0.0004, +0.0172] | our five seeds |
| ours, graph: attention against the mean (D − C) | −0.0027 | [−0.0082, +0.0027] | our five seeds |
| ours, light route: ProtScape + ESM-2 against scrambled | +0.0207 | [+0.0100, +0.0313] | 258 diseases, one seed |
| ours, light route: ProtScape + ESM-2 against ESM-2 | +0.0132 | [+0.0034, +0.0229] | 258 diseases, one seed |

The comparison is approximate and should be stated as such: their +0.0108 is measured on top of TxGNN-U,
which already contains the graph update, while our gains are measured on top of plain TxGNN (0.7978). In
order of magnitude our graph gain equals their cell layer and stays well below their full stack; all of
these intervals overlap, and theirs does not clear a 95 % test either. **No measurement of ours shows
that the gain comes from cell context, which is CellAwareGNN's hypothesis.**

---

# 3 · Provenance

| numbers | file(s) | produced by |
|---|---|---|
| §1.1 baseline and diagnostics | [`common/results/runs.csv`](runs.csv), [`common/results/logs/*.log`](logs/) | `TxGNN/slurm/{reimport,exclrev,frac05,nopre,run_timing}.sbatch`, parsed by `common/src/protscape_cagnn/eval/log_parser.py` |
| §1.2 arm means, all metrics | `$CAGNN_ROOT/diagnostic/paper_metric/summary.csv` + `rows_seed{1..5}.csv` | `common/scripts/eval_paper_metric.py` (`common/slurm/eval_paper_metric.sbatch`) |
| §1.2 scoring logs | `diagnostic/paper_metric/eval_1_5309852.log`, `eval_{2..5}_5309855.log` | same |
| §1.2.3, §2.4 paired contrasts | `$CAGNN_ROOT/diagnostic/paper_metric/paired_intervals.txt` | `common/paired.py` |
| arm training runs | `logs/arm_<task>_<job>.log`, one per arm and seed — see the map below | `common/slurm/run_arm.sbatch`, `common/src/protscape_cagnn/runner/` |
| injection coverage, feature build | `logs/features_5247103.log`, the `[match]`/`[inject]` lines of every arm log | `common/slurm/features.sbatch`, `common/src/protscape_cagnn/features/` |
| §1.3 drug-level light route | `$CAGNN_ROOT/why/drug4/*.csv`; logs `drug4_52860{98..102}_{0..3}.log`, `drug4fix_5309990_{0..3}.log` | `TxGNN/drug4.py` (`TxGNN/slurm/drug4_fix.sbatch`), read by `TxGNN/cmp4.py` |
| §1.4 kernel regression, drug level | `logs/drug2_5279323.log`, `why/drug2.json` | `TxGNN/drug2.py` |
| §1.5 pooled at protein level | `why/pool/{scores,pooled_scores}_{A,C}_{1..5}*.csv`, `pooled_{popularity,random}_max.csv`, `summary_AC.txt`; logs `score_pairs_*_53099{12,38..46}.log` | `TxGNN/scripts/score_pairs.py`, `TxGNN/pool_targets.py` |
| §2.2 protein level, cell context | `logs/prot2_5278975.log`, `why/prot2.json` (contexts: `why/{prot,ctx}.json`) | `CellAwareGNN/prot2.py`, `prot.py`, `ctx.py` |
| §2.1 published values | CellAwareGNN's table and the ProtScape preprint; repeated in `common/paired.py` and `TxGNN/cmp4.py` | not ours |
| unit tests behind the measurement code | `logs/tests_5310473.log` | `common/slurm/tests.sbatch`, `common/tests/` |

## Which log trained which arm

The task index is `(seed − 1) × 5 + {A:0, B:1, C:2, D:3, E:4}` for the first block, 25–34 for F and G,
35–44 for J and K. Files are `$CAGNN_ROOT/logs/arm_<task>_<job>.log`.

| arm | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|
| A | `reimport_5243225.log` | `arm_5_5247895` | `arm_10_5248306` | `arm_15_5251712` | `arm_20_5251712` |
| B | `arm_1_5247592` | `arm_6_5247895` | `arm_11_5248306` | `arm_16_5251712` | `arm_21_5251712` |
| C | `arm_2_5247592` | `arm_7_5247895` | `arm_12_5248306` | `arm_17_5251712` | `arm_22_5251712` |
| D | `arm_3_5247592` | `arm_8_5247895` | `arm_13_5248306` | `arm_18_5251712` | `arm_23_5251712` |
| E | `arm_4_5303303` | `arm_9_5303303` | `arm_14_5303303` | `arm_19_5303303` | `arm_24_5303303` |
| F | `arm_25_5252130` | `arm_27_5252130` | `arm_29_5252130` | `arm_31_5260307` | `arm_33_5260307` |
| G | `arm_26_5252130` | `arm_28_5252130` | `arm_30_5252130` | `arm_32_5260307` | `arm_34_5260307` |
| J | `arm_35_5260616` | `arm_37_5260616` | `arm_39_5260616` | `arm_41_5260616` | `arm_43_5260616` |
| K | `arm_36_5260616` | `arm_38_5260616` | `arm_40_5260616` | `arm_42_5260616` | `arm_44_5260616` |

Arm A seed 1 is the `reimport` run itself (`runs/reimport/`), which is why it has no `arm_*` log; A seeds
2–5 are in `runs/arms/TxGNN_A_<seed>_pregenerated_test` (seed 2 also reachable as `runs/A_seed2/`). Job
5247121 (tasks 1–3) died on a `KeyError: ['x_name']` and was rerun as 5247592; only the rerun produced
models.

Measurement notes, and what the numbers do not cover:
[`common/docs/paper-metric.md`](../docs/paper-metric.md),
[`common/docs/known-limitations.md`](../docs/known-limitations.md),
[`common/docs/diagnostic-protscape.md`](../docs/diagnostic-protscape.md).

The tables of §1.2, §1.2.3, §1.3 and §1.5 were recomputed from the files named above on 2026-12-13 and
reproduce them exactly; §1.1, §1.4 and §2.2 are transcribed from the logs named with each table.
