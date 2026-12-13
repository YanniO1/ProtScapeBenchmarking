# Diagnostic: why don't the ProtScape arms beat the reference? (seed 1)

Date: 2026-12-09. Phase 1 = read-only, CPU, no job. Nothing was written to `runs/`, `logs/` or `features/`.
Scripts: `scripts/diagnostic/t1…t4` (`python -I`, `weights_only=True`, `mmap`). No training code modified.

**Starting point (given, seed 1, micro AUPRC)**: A 0.7976 · B 0.7967 · C 0.7977 · D 0.7904.
These are **differences of 0.0001 to 0.0009 between A, B and C**. We do **not** (yet) have the between-seed variance: until
seeds 2 and 3 are finished, these gaps cannot be said to be anything but noise. D is at −0.0072 from A.
This section is a **given value, not measured here**.

## Test table

| Test | Measure | Value | Conclusion (1 sentence) |
|---|---|---|---|
| 1 | `‖inp[covered] − mean.npy‖_F`, pretrained and finetuned model C | **0** (max abs 0) | The features reach the model and are neither reinitialised nor modified; the wiring correctly reads what was injected. |
| 1 | same for B (permuted) and A | B: 14.59; A: 14.60 (`‖mean‖_F` = 10.32) | B does hold the same permuted vectors (different from C) and A the Xavier ones. |
| 1 | checksum of the 12,828 uncovered nodes | −7.2962800754 in A, B, C (norm diff 0) | The uncovered nodes are identical between arms, as expected. |
| 2 | cosine of random pairs (2·10⁶) | ProtScape: mean 0.0024, standard deviation **0.1544**, q1% −0.338, q50% −0.0015, q99% 0.387; drawn Xavier: 0.00002, **0.1000**, −0.232, 0.0001, 0.232 | ProtScape genes are more correlated with each other than chance (standard deviation ×1.54), without being extreme. |
| 2 | effective rank (exp of the entropy of s/Σs) | ProtScape **89.88**/100; Xavier 99.92; A's real Xavier 99.91 | The rank is reduced by about 10%, not collapsed. |
| 2 | variance explained by PC1 / 5 / 20 | ProtScape 0.110 / 0.259 / 0.556; Xavier 0.012 / 0.057 / 0.223 | ProtScape concentrates its variance in a few directions (PC1 ×9.5 chance). |
| 2 | unordered pairs with cos > 0.9 / 0.5 / 0.3 (out of 109,246,371) | ProtScape 1,893 / 276,813 / 3,376,595; drawn Xavier 0 / 8 / 130,894 | Near-duplicates exist (1,893 pairs > 0.9, 0 in Xavier) but stay rare (0.0017% of pairs). |
| 3 | AUROC "same pathway vs. chance" (cosine), 2,006 genes, 54,363 pairs each | (a) raw 1,536 dim **0.666** [0.663, 0.669]; (a) centred **0.784** [0.782, 0.787]; (a′) PCA-100 of (a) **0.784**; (b) `mean.npy` 100 dim **0.737** [0.735, 0.740]; (c) A's real Xavier **0.497** [0.493, 0.501] | Pathway information exists (0.78), it largely survives the random projection (0.74), and Xavier sits at 0.5 as expected. |
| 4 | test drug-disease edges' drugs with ≥1 covered protein neighbour | 0.848 (1,599 drugs); 85.2% have ≥1 neighbour | Drug coverage is good. |
| 4 | diseases with ≥1 covered neighbour | 0.656 (2,054 diseases); 66.1% have ≥1 neighbour | 34% of diseases have no protein neighbour at all in the KG; only 0.5 point more have neighbours but none covered. |
| 4 | mean covered neighbours per drug / per disease | 6.69 (median 4) / 24.26 (median 3) | Very skewed distribution for diseases. |
| 4 | test edges where BOTH the drug AND the disease have a covered neighbour | **0.688**; drug alone 0.906; disease alone 0.757; neither 0.025 | About 69% of test edges see ProtScape information at both ends. |
| 4 | share of the KG's `drug_protein`/`disease_protein` edges whose protein is covered | **0.9015** / **0.9056** (overall node coverage: 14,782/27,610 = 0.535) | The covered genes are the ones with edges: coverage is not off-target, it is in fact concentrated on connected genes. |

## Detail and caveats, test by test

### Test 1: do the features reach the model?
*Code read (measured, read of the real code)*:
- `utils.initialize_node_embedding` (called by `model_initialize`, `TxGNN.py:95`) creates `G.nodes[ntype].data['inp']` = `nn.Parameter(..., requires_grad=False)` Xavier: **frozen**, no `ParameterDict` `self.emb`.
- `HeteroRGCN.forward_minibatch` (`model.py:509`) reads `blocks[0].srcdata['inp']`; `forward` (`model.py:521`) reads `G.nodes[ntype].data['inp']`. The first layer therefore only reads `inp`.
- `finetune` does not reinitialise `inp`. `load_pretrained` calls `model_initialize` (which draws a fresh Xavier) then reloads `node_embs.pt`; `train.py` calls it only after finetuning and only with `--disease_eval`, so not before training.
- `save_model` writes `node_embs.pt` = `G.nodes[ntype].data['inp']` as is.

*Measure*: `node_embs.pt` loaded on CPU with `weights_only=True` (`requires_grad=False`, 27,610 rows, standard deviation 0.008488 for A…C). For C (pretraining and finetuning): standard deviation of the 14,782 covered rows 0.008486 = `mean.npy`'s standard deviation, zero difference.
*Limit*: this is the **saved** value of `inp`; that the layer reads it is established by the code (lines above), not by a runtime trace. For D the features are recomputed at every pass through the attention; not tested here (model D has no attention saveable like `node_embs`).
*Note*: A's overall standard deviation (0.008495) matches sqrt(2/(100+27610)), which confirms 27,610 nodes (see `known-limitations.md`).

### Test 2: discriminability
Hypothesis "ProtScape features are more correlated than chance, hence worse as identifiers": **supported in direction, weak in size**. The effective rank stays at 89.9; rows have more variable norm (coefficient of variation 0.325 against 0.045 for Xavier). Column centring was done at construction time (the mean vector is 1.5·10⁻⁸ of the rows' norm), hence raw = centred.
*Not tested*: whether this correlation **actually harms** training.

### Test 3: does functional information survive?
Sample: 2,006 covered genes drawn from 126 `pathway_protein` pathways (5 to 100 covered genes), seed 0. "Same pathway" pairs: 54,363; "chance" pairs: same count, **excluding any pair sharing any pathway** in the KG. Mean per gene over its median 79 instances (no gene with 0 instances), read via `mmap`, 134 s.
- (a) raw 0.666 < (a) centred 0.784: the raw version is dominated by a common component (mean cos 0.31 for chance); column centring (on the sample) removes it.
- (a′) PCA-100 = 0.784: 100 dimensions are enough to keep all the signal; the loss is not due to dimension.
- (b) 0.737: the **random projection** 1,536 → 100 loses 0.047 AUROC relative to the best 100-dim projection (PCA). (b)'s centring is over the 14,782 genes and not the sample (a minor protocol difference).
*Caveats*: (i) two genes of the same pathway may be paralogues whose embedding is close for another reason; (ii) this test does not say whether this information is **already in the graph** (the `pathway_protein` edges are there); (iii) a single sample draw.

### Test 4: coverage
Seed-1 test set (`testset_pkg_seed1/test_edges_nodeid.csv`, 1,754,931 edges, of which **13,786 drug-disease**: 3,280 indication, 9,571 contraindication, 935 off-label). Relation by relation: drug coverage 0.832 (indication), 0.891 (contraindication); disease 0.676 / 0.733. Only relations without the `rev_` prefix were kept.
The file also holds 24,404 test `disease_protein` and 7,650 `drug_protein` edges, consistent with the §4.2 reading (structural edges are also held in the export); **not analysed here**.

## Ranking of the hypotheses

| # | Hypothesis | Support | Against | Status |
|---|---|---|---|---|
| 1 | **Information already in the graph** | `pathway_protein`, `protein_protein`, `disease_protein`, `drug_protein` edges already carry functional similarity; 90% of drug/disease-protein edges point to a covered gene, so the GNN already gets this signal through message passing. The A/B/C gaps are ≤ 0.001. | Not measured: no test removed this information from the graph. | **most plausible, untested** |
| 2 | Features weakly discriminant as identifiers | Cosine standard deviation ×1.54, effective rank 89.9, PC1 11%; 1,893 pairs > 0.9. | High rank, near-duplicates rare; effect on training not measured. | possible, weak |
| 3 | Information lost at the projection | The random projection loses 0.047 AUROC (0.784 → 0.737). | 0.737 remains against 0.497 for Xavier: pathway information is present at 100 dim. | ruled out as the main cause, partial loss measured |
| 4 | Off-target coverage | — | 90% of drug/disease-protein edges point to a covered gene; 69% of test edges have a covered neighbour at both ends; but 34% of test diseases have no protein neighbour at all in the KG (hence nothing to cover). | ruled out |
| 5 | The wiring does not read the features | — | saved `inp` = `mean.npy` to within 0 (C); the code reads `inp` | ruled out (except D, not checked) |
| 6 | Gaps = seed noise | A/B/C within 0.0001–0.0009 | Between-seed variance **unknown**; seeds 2 and 3 in progress | untested, to resolve before any conclusion |

D (−0.0072) is not explained by these tests: the nature of its gap (attention trained at finetuning after pretraining with random weights, see `abmil-pretrain-gap.md`) remains an **assumption**, not measured here.

## Update: arms F and G, exploratory

After seeds 2 and 3 (micro AUPRC, mean of the 3 seeds: A 0.7894 · B 0.7894 · C 0.7934 · D 0.7874; A's between-seed standard deviation 0.0074),
arms **F "constant"** and **G "ProtScape + random"** were decided. **They are exploratory**: chosen after seeing the results,
so they should not be read as pre-registered comparisons. On seeds 2 and 3, the gaps between A, B, C and D (≤ 0.004) are smaller than
A's between-seed standard deviation (0.0074): values **given**, not recomputed here.

- **F**: constant vector = mean of A's Xavier vectors (same seed), **rescaled** so that its root-mean-square equals the standard deviation
  of A's Xavier. Without this rescaling, the raw mean of 27,610 draws is about 166 times smaller than Xavier (1/√27,610): that would
  measure "crushed inputs", not "no identifiers". Departure from the suggestion "the raw mean": chosen and flagged, `rescale=False` restores it.
- **G**: `(A's Xavier + mean.npy)/√2` on the covered nodes. Both terms already have the target standard deviation `s`; independent, `var(X+M) = 2s²`, so dividing by √2
  keeps `s²` and gives a 50/50 variance split. Checked: the mix's standard deviation is 0.008494 against 0.008492 for Xavier on the same nodes (wiring check on the real
  data) and 0.008482 against the target 0.008486 with the real `mean.npy` (unit test, 1% tolerance on variance). The identity assumes X and M are uncorrelated (not checked beyond these measures).
- G's uncovered nodes: 12,828 rows identical to A's Xavier, identical checksum (checked).
- Indices `25 + (seed−1)·2 + (0 for F, 1 for G)`; seeds 1 to 3: `--array=25-30%4`. Nothing is submitted.

## Ruling out an implementation bug: trace, sensitivity, positive control (2026-12-10)

Question: F ≈ A (given value) does not distinguish "the model does not use the gene vectors" from "the vectors never reach the computation".

### 1) Execution trace (MEASURED, CPU, read-only): `scripts/diagnostic/t5_trace_first_layer.py`

Method: `model.pt` and `node_embs.pt` loaded with `weights_only=True`; real `HeteroRGCNLayer` layers (the saved model's weights);
call to the **real** `HeteroRGCN.forward(..., return_h=True)` (the predictor is not needed, `h` is returned before it), with a `forward_pre_hook`
on `layer1`. Subgraph: up to 4,000 real edges per kg1 relation (157,179 edges, 129,312 nodes, 50 edge types), real ids,
`inp` = `node_embs.pt`. *The DistMult predictor and split loading are not exercised here.*

| | Model C (seed 1) | Model A (reimport) |
|---|---|---|
| `layer1`'s input for `gene/protein` = `G.nodes['gene/protein'].data['inp']` | **yes**: same memory storage (`data_ptr` equal) and `torch.equal` | **yes** (same) |
| shape / standard deviation / Frobenius norm | (27,610, 100) / 0.008488 / 14.103 | (27,610, 100) / 0.008495 / 14.114 |
| mean row norm | 0.0826 | 0.0849 |
| layer-2 output for genes, `inp`→0: ‖h′−h‖/‖h‖ | 0.361 | 0.189 |
| same, `inp` rows shuffled between genes | 0.423 | 0.215 |
| same, `inp`×10 | 2.896 | 1.526 |
| same, `inp` = 0 on all OTHER types | 0.272 | 0.348 |

**Conclusion: layer 1's input is indeed `inp`, and its values do change the output (mechanically).** This is not a performance measurement:
the subgraph is a sample (much lower degrees than in the full graph), a single cut, and the perturbed outputs are out of distribution.
A claim that "the wiring does not send the vectors" is therefore ruled out; "the model uses them to *predict*" is not.

**Structural point worth knowing** (read in `HeteroRGCNLayer.forward`, `model.py:398`): there is **no self-connection**; a node's output is the mean of
the messages from its **neighbours** (`fn.mean`). A gene's `inp` therefore only enters the representation of its neighbours (drugs via `drug_protein`,
diseases via `disease_protein`, other genes…). The evaluated nodes are drugs and diseases: a gene's vector reaches them only through
neighbouring genes. A drug or disease with no protein neighbour gets no gene information at all (see test 4: 15% of drugs, 34% of test diseases).

### 2) Evaluation sensitivity (DESCRIBED, NOT RUN, NOT TESTED)

*Measure.* On the finetuned A and C models (seed 1), evaluate the **same** model with `gene/protein`'s `inp` replaced by (a) rows shuffled between the 27,610 genes, (b) zeros,
then compute the test micro AUPRC; the other types keep their `inp`. No retraining.
*Files.* `scripts/diagnostic/t6_eval_sensitivity.py` and `slurm/diagnostic_eval_sensitivity.sbatch` (written, **never run**, nor submitted). The script is **untested**: it cannot run
under 8 GB (loading kg1 + a full-graph pass) and follows the API read from `TxGNN.py`, not executed.
*Command (on request).* `sbatch slurm/diagnostic_eval_sensitivity.sbatch` (`--gres=gpu:1`, 24 GB, 45 min max).
*Cost.* ≈ **0.25 GPU-h** (unmeasured estimate: a few minutes of loading, then 2 models × 3 negative draws × 3 variants = 18 passes). Read-only on `runs/`, writes only to `$CAGNN_ROOT/diagnostic/`.
*Protocol caveats.* (i) Test negatives are drawn at random: the "orig" value **will not exactly reproduce** the one in the log (0.7976 for A); each variant is compared to "orig" on the **same** negatives, and the spread across the 3 draws gives the evaluation noise. (ii) The ±0.003 criterion is yours; read it against this measured noise.

| Result (variant − orig, same negatives) | What it would mean |
|---|---|
| A and C: shuffle and zeros within ±0.003 | The model **ignores** gene inputs at evaluation: F ≈ A would be explained (nothing to lose), and ProtScape cannot help in this architecture as trained. |
| A drops, C drops as much | The model uses the gene inputs, but **as identifiers**: what is put there matters little as long as rows are distinct. |
| C drops **more** than A | The model relies on ProtScape content. |
| A ≈ orig, C drops | Unlikely; would signal that C learned something other than A. |
*Limits.* Zeros and shuffled rows are out of the training distribution: a drop says the model depends on these inputs, not that they are "good". No drop at evaluation also does not prove a model **trained** without them would score the same.

### 3) Positive control (PROPOSED, NOT IMPLEMENTED)

Goal: an arm where the genes' `inp` carries information known to be expected to change the score, to see whether the pipeline transmits it.

**H "SVD of the training graph"**: genes' `inp` = the first 100 singular vectors (rescaled to Xavier) of the gene × (drugs ∪ diseases) adjacency matrix, built
**only** from `drug_protein` and `disease_protein` edges of the **training graph** (`data.df_train`), never those of the test set.
*Cost*: one run (≈ **1.25 GPU-h**, seed 1) plus a sparse SVD (27,610 × ≈ 25,000, a few minutes of CPU, **unmeasured**). Files to write: an arm `H` in `arms.py` and a tested pure function, on the model of F and G (not done).
*What it would prove.* If H clearly beats A (beyond the 0.0074 between-seed standard deviation): the pipeline transmits and uses informative gene vectors; F ≈ A and C ≈ A then mean that ProtScape's content adds nothing over the graph or is not usable, not that there is a bug.
If H ≈ A: **ambiguous**: either the gene vectors are not used (consistent with 2), or the SVD is redundant with the graph because it is drawn from it. This control is therefore conclusive in one direction only.

**H10 "×10"**: the same vector multiplied by 10 (i.e. `inp`×10 of A, C or F). *Cost*: 1.25 GPU-h per run.
*What it would prove*: whether the score reacts to the input's scale. This is a **weak** control: layer 1 is linear with bias, the weights can absorb the scale, and the trace in (1) already shows the output changes (×2.9 and ×1.5 in relative norm) without saying anything about performance. Not to be confused with a *content* control.

**My recommendation**: **(2) first** (0.25 GPU-h, no retraining); if A and C stay within noise, H will only confirm it, and the diagnosis will point to hypothesis 1 (information already in the graph); otherwise H (SVD) is the content control to launch. I do not propose an "oracle control" that would inject test edges: test edges link drugs and diseases, not genes, so the information would not pass through the genes' `inp` and it would be a leak with no diagnostic value.

## Phase 2: proposed experiments (not run)

Reference cost: a 500-epoch run costs about **1.25 GPU-hour** (A: 1 h 14 measured in `reimport_5243225`), D's cost is not measured.
Base command (to run on request), by editing `runner/arms.py` / `train.py`:
`sbatch --array=<i>%4 slurm/run_arm.sbatch` (`--gres=gpu:1`, `CAGNN_EXCLUDE_REV=1`).

**(a) "Constant" arm**: all genes have the **same** vector (same norm as Xavier), hence no identifier. *Measure*: how much the model depends on random identification.
*Cost*: 1.25 GPU-h per seed. *Reading*: if "constant" ≈ A (0.7976), Xavier identifiers are useless and nothing injected will help: the information comes from graph structure (hypothesis 1). If clearly lower, identifiers matter and B/C may be limited by their weaker discriminability (hypothesis 2).
**(b) "ProtScape + random"**: `Xavier + α · ProtScape` normalised (or 50/50 concatenation if `n_inp` allows it). *Measure*: add similarity without losing identification. *Cost*: 1.25 GPU-h per seed and per α (α ∈ {0.5, 1}). *Reading*: if (b) > A, similarity helps as long as identification is kept; otherwise ProtScape adds nothing over the graph.
**(c) "decorrelated"** (PCA whitening of `mean.npy`): *Measure*: remove the correlation (effective rank → 100). *Cost*: 1.25 GPU-h per seed. *Reading*: if C-whitened > C, hypothesis 2 is confirmed; otherwise ruled out. *Risk*: whitening amplifies low-variance directions (noise).
**(d) Evaluation by stratum** (A against C on pairs where both the drug AND the disease have covered neighbours, 68.8% of edges). **Per-edge predictions are not saved**: `finetune/` only holds `config.pkl`, `model.pt`, `node_embs.pt`. They are **recoverable without retraining** by reloading `model.pt` and `node_embs.pt`, but this requires a full-graph pass over the test set (not feasible under 8 GB nor without a job). *Cost*: about **0.2 GPU-h per model** (unmeasured); A, B, C only, since D's attention is not in `node_embs.pt` (the `state_dict` holds `injector.*`, which a strict `load_pretrained` would refuse without rewiring the attention). *Reading*: if C > A on covered pairs and < A elsewhere, the effect exists but is diluted; if C ≈ A everywhere, hypothesis 1.

### The two I'd keep
1. **(a) "constant"**, because it separates hypotheses 1 and 2: it is the only test that says whether the model uses the features for anything beyond identifying nodes. Test 3 shows the pathway information is in the features; (a) says whether the model needs it.
2. **(b) "ProtScape + random"**, because it isolates the favourable version of the idea: everything ProtScape has that is better than Xavier (similarity) without what it has that is worse (correlation, reduced rank). If (b) doesn't beat A either, the information is already in the graph.

(d) costs little and can run alongside, but settles nothing until the between-seed variance is known. I would not run (c) first: test 2 shows a moderate correlation, and (b) works around it.

**To do before anything** (at no cost): wait for the between-seed variance (seeds 2 and 3), since without it the gaps of 0.0001 to 0.0009 cannot be read.
