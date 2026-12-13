# "Per-disease" ABMIL on frozen ProtScape embeddings

*Status: prepared, NO run launched as of writing the analysis rule (§4). Exploratory.*

## 1. Question

The question is whether the prediction "is this drug indicated for this disease?" can be made **for a single
disease**, by extending ProtScape's ABMIL with **frozen** embeddings, with no graph and no TxGNN.
In ProtScape, a gene is a bag of 207 context vectors and the ABMIL reduces it to predict whether the gene is a
therapeutic target of ONE disease. Here the unit becomes the **drug**: its bag = the context vectors of its target proteins.

## 2. Design

| Element | Choice |
|---|---|
| Disease | Parkinson's = MONDO:0005180. In PrimeKG it is the grouped node "Parkinson disease" (`node_index 28547`, component `5180` of its `node_id`); `find_disease` refuses to choose if there are 0 or several. |
| Positives | drug with an `indication` edge to the disease in the **whole** `kg1/kg.csv`. |
| Candidates | drugs with ≥ 1 target (`drug_protein`) covered by ProtScape (14,782 genes, matching by uppercase symbol, `injection/match.py`). Independent of the disease. |
| Negatives | candidates without an `indication` edge to the disease. Contraindicated / off-label drugs stay negative (counted in the report). |
| A drug's bag | all the (target gene, context) instances of its covered targets, **flat bag**, no two-level pooling. |
| PRIMARY input | the release's raw 1536-d (see §5), standardised per dimension. |
| SECONDARY input | the 100-d projections from `$CAGNN_ROOT/features/` (same instances, alignment checked, §5). |
| Head | gated ABMIL, att256, 8 heads: `tanh(Vx)·sigmoid(Ux)` → 256, `w` → 8, softmax over the bag's instances, per-head weighted sum, **concatenation of the 8 heads** (8·D), linear classifier → 1 logit. Concatenation (not an average as in arm D) because the release's linear classifier has an input of `8·3072+…`. No bias in V/U/w, as in `injection/abmil.py`. Computed without materialising the 8 vectors (the classifier is linear); equivalence checked against the literal version. |
| Loss / optimizer | BCE with **negative resampling at every epoch** (all positives + 10× negatives, `pos_weight=10`), Adam `lr=1e-4`, `weight_decay=1e-4` (the release's names), 100 epochs max, patience 15, batches of 32. Identical across all variants. |
| Validation | an inner fold within training, grouped like the outer one; stops on the **balanced** validation loss. The test fold is never used to tune. |

### Variants (same folds, same seeds)

* **(a)** ABMIL, real vectors.
* **(b)** mean: the same model with `a_ih = 1/n` (same classifier, same init) — the only difference is the weighting.
* **(c)** ABMIL, vectors **permuted between genes**: the same scheme as arm B (`cyclic_derangement`, a single cycle, no fixed point), bags moved **whole**, seed = the cross-validation seed. Preserves the multiset of vectors and the number of targets per drug. **Does not preserve** a drug's bag size (it receives other genes' bags): this is inherent to a permutation between genes of different sizes; the gap is printed (`size_shift`). The request said "keep the bag sizes": that is true of the multiset of gene bags, false of the per-drug sum.
* **(d)** ABMIL, **one fixed Gaussian vector per gene** repeated over its bag size (sizes preserved). Scale: the inputs of ALL variants are standardised (σ=1 per dimension); N(0,1) is therefore the scale of the real vectors. A σ≈0.0085 (the graph's Xavier) would have a scale unrelated to these inputs; a deliberate departure from the letter of the request.
* **(e)** a popularity baseline, with no embeddings: logistic regression (balanced classes) on `log1p(number of indications for OTHER diseases)` and `log1p(number of covered targets)`. The first term EXCLUDES the target disease.

### Anti-leakage guard
Salts and derivatives have the same set of targets, hence the same bag. Outer folds: `StratifiedGroupKFold` grouped by **signature = set of covered targets** (the bag's identity). An assertion in the run checks that no signature is in two folds; it is also tested.

### Metrics (per fold, per seed)
* **PRIMARY**: AUPRC on a balanced list (all positives of the test fold + as many negatives from the test fold), averaged over **10 draws** of negatives. Draws fixed by `(negative seed 0, CV seed, fold, draw)`: **identical across all variants**. Chance: 0.5 is a **limit**; for few positives per fold, the expected AUPRC of a random order is higher (k=1: exactly 0.75; k≈5: ~0.6). It is computed (`balanced_chance`) and printed next to each value.
* **SECONDARY**: AUPRC and AUROC over the fold's whole pool, with the **prevalence** (= the AUPRC's chance level) alongside; AP@10 and Recall@10 (the conventions of `eval/paper_metric.py`).
* Repetition: grouped stratified cross-validation, 5 folds × 5 seeds.

## 3. Candidates, positives (counted on the real data, no model)

Output of `scripts/per_disease_prepare.py --labels-only`:

| | |
|---|---|
| drugs with a target in the KG | 6,282 |
| dropped (no covered target) | 134 |
| **candidates** | **6,148** |
| **Parkinson's positives among the candidates** | **26** (out of 27 KG indications; 1 drug dropped) |
| negatives | 6,122, of which 38 contraindicated / off-label for Parkinson's |
| prevalence | 0.0042 |
| covered targets per drug | mean 3.73, median 1 |
| bag size (instances) | mean 323.4, median 140, max 26,689 |
| distinct target genes / 1536-d instances | 2,793 / 237,017 (1.46 GB in float32) |

With 26 positives, a test fold holds ≈ 5 of them: **the noise is very large** (see §6).

## 4. ANALYSIS RULE (written before any run; will not be changed after seeing the results)

* **Primary contrasts**, paired by seed and by fold, on the PRIMARY metric (balanced AUPRC):
  **(a) − (c)** (real ABMIL minus permuted) and **(a) − (b)** (ABMIL minus mean).
* **"Demonstrated"** only if the mean paired difference is **≥ 0.03 AUPRC** AND the 95 % bootstrap confidence interval
  (percentile, 2,000 replicates) **excludes 0**. The bootstrap resamples **positive drugs** (with replacement), not just
  the seeds: the seeds reuse the same drugs and underestimate the variance. Implementation: a positive drawn `m` times weighs `m`
  in each list's weighted AP, the negatives weigh `Σm / n_neg` (the list stays balanced); a fold with no drawn positive is skipped.
* The 0.03 threshold is a **heuristic fixed before the data**, since the noise floor is unknown.
* **All** variants and all seeds are reported whatever the result. **No tuning after the results**
  (the training constants of §2 are fixed here).
* **Secondary, exploratory diseases**, chosen **by candidate positive count alone**, excluding Parkinson's, before any result
  (ties → smaller `node_index`):

  | node_index | disease | candidate positives |
  |---|---|---|
  | 33577 | hypertensive disorder | 94 |
  | 36035 | hypertension | 94 |
  | 37888 | allergic rhinitis | 77 |
  | 83791 | vasomotor rhinitis | 77 |
  | 29078 | rheumatoid arthritis | 63 |

  All are reported. **Known caveat**: the pairs (hypertensive disorder, hypertension) and (allergic rhinitis, vasomotor rhinitis) have
  the same counts and are probably near-redundant; the "count alone" rule is applied to the letter, with no deduplication.
* **No head-to-head comparison with TxGNN or CellAwareGNN**: those models see the disease's indications differently during training (graph, disease-by-disease split, prototypes). The only limitation stated here.

## 5. The 1536-d data (where, what type, what size)

* File: `$CAGNN_BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt`, 6,887,610,577 bytes.
* Content: `embeddings` = 207 **float32** tensors `(n_proteins_in_context, 1536)` (e.g. context 140: 6,578 × 1,536), `protein_names`, `cell_ids` (integers). 1,118,253 instances.
* Read via `mmap` with `weights_only=True`, only the target genes' rows (`perdisease/extract.py`).
* **Checked (60-gene probe)**: the 100-d instances of `features/instances.npy` are exactly `(x1536 @ proj − shift) · scale` (max gap 0.0), and the contexts match instance by instance.

## 6. Limitations

* **Few positives** (26 for Parkinson's): ≈ 5 per test fold; a fold's balanced AUPRC varies enormously. The bootstrap over drugs shows this, it does not fix it.
* **Input scale**: per-dimension standardisation computed on the target genes' instances (no label, but transductive).
* **Permutation**: a drug's bag size is not preserved (§2 variant c).
* **Head ≠ release**: an operator of the same family, not the distributed weights.
* **Negatives**: "without indication" is not "ineffective"; indications missing from the KG are counted as negative.
* **No comparison to the GNN** (§4).
* **Chance**: `balanced_chance(k)` on the balanced list (0.5 only when k is large), prevalence on the pool.
* **(c) does not destroy gene identity**: the permutation is a gene → vector bijection, so a test drug that shares targets with training (a frequent case) can still be recognised by its permuted vectors. The (a) − (c) contrast therefore measures biological content **beyond a plain gene-identity code**, not "embeddings vs. nothing"; (d) (fixed random code) is the same kind of identity control, and (e) is the control with no embeddings.

## 7. What was run / not run (at the time of delivery)

**Run**: `tests/test_perdisease.py` (29 tests OK, CPU); `per_disease_prepare.py --labels-only` (the counts of §3); full extraction of the cache
(`$CAGNN_ROOT/per_disease/cache`, 237,017 instances, 1.46 GB, ~1 min, peak not measured); 1536-d ↔ 100-d alignment probe (gap 0.0);
**CPU smoke test** `per_disease_run.py --seed 1 --only-folds 0 --max-epochs 2` (5 variants, 1 fold, 2 epochs, 4 min 26 s, peak memory 4.5 GB):
it proves the pipeline runs end to end, **its numbers are not results** (2 epochs, 1 fold) and were used for no tuning.
**Not run**: any full training, on GPU or not; `per_disease_analyze.py` on real, full `oof_*.npz` files (tested only via synthetic `evalmetrics`); the 100-d source; the secondary diseases.
