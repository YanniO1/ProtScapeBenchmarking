# Structural bias in drug-to-protein therapeutic target benchmarking
Historical phase record: superseded for overall conclusions by target_benchmark_final.md.

**Status:** P0–P6 results, 13 December 2026. Complement to `common/results/report.md`, §1.5. Real-score comparisons pending. No new model training.

## Motivation

A drug–disease prediction can be transferred to a therapeutic protein target by aggregating the scores of drugs targeting that protein. However, targets differ in their degree, and the therapeutic target labels themselves are related to clinical drug evidence. A high protein-level score may therefore reflect graph structure, knowledge availability, or the pooling rule rather than disease-specific predictive information. We test how much apparent discrimination can arise without informative drug scores, and whether normalization reduces this effect under a controlled null.

## Methods

We use the original ProtScape therapeutic target splits for 15 diseases, with fold 0 held out. The graph is PrimeKG (recorded SHA-256 `0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69`). We retain `drug_protein` edges with display relation `target`, deduplicate by gene symbol and drug node, and uppercase gene symbols. The mapping contains 16,380 unique gene–drug pairs, 2,836 gene symbols and 5,690 drug nodes. No ambiguous target symbols were detected by the implemented source-ID check; this does not establish universal identifier equivalence. The full graph includes 9,388 unique indication pairs. A covered protein has at least one mapped drug. Metrics are computed per disease, then averaged with equal disease weights; AP is threshold-grouped average precision and AUROC uses average ranks for ties. Full-cohort degree evaluations include degree zero. Pooling experiments use covered, unambiguous fold-0 proteins only. The original split files are identified by recorded hashes in `split_provenance.csv` in the source archive.

For target set T(p) of size n, let U(a,d) be independent uniform random scores across distinct drugs within a disease. In the primary null, a drug has the same score for all proteins it targets. A diagnostic alternative draws scores independently for each drug–protein association, which does not preserve this dependency. We evaluate maximum, mean, mean of the largest min(3,n) values, and adjusted maximum M^n, where M is the maximum score. Under independent continuous uniform scores, P(M ≤ x)=x^n and E[M]=n/(n+1); hence M^n is uniform marginally regardless of degree. Shared drugs induce dependence between proteins, which the correction does not remove. Drug popularity counts indications across the full graph and is a retrospective descriptive control, not a split-safe predictor. Degree-only assigns n as the score for every disease. The constant baseline assigns an identical score to every protein (AP equals prevalence).

For each disease and population we generate 500 Monte Carlo replicates using NumPy's default RNG (seed 42). Pooling methods within a random-score family reuse the same draws. Macro replicate summaries average the corresponding replicate indices over all 15 fixed diseases. We report empirical 2.5th and 97.5th percentiles of these macro replicates; these are conditional null intervals, not confidence intervals for trained models or disease populations. No hyperparameter is selected using these test labels.

## Results

### Coverage and degree

There are 24,093 labelled protein–disease slots overall and 23,553 covered slots. The original fold 0 contains 4,017 slots (308 positive, 3,709 negative); 3,933 are covered (272 positive, 3,661 negative). Positive retention is 88.31% by pooled counts versus 98.71% for negatives (macro retention 88.52% and 98.73%). Coverage is not missing uniformly by label.

| Degree-only evaluation | Macro prevalence | Macro AP | Macro AUROC |
|---|---:|---:|---:|
| All labelled slots, all folds | 0.0831 | 0.2231 | 0.6131 |
| Covered slots, all folds | 0.0753 | 0.2373 | 0.6891 |
| All labelled fold-0 slots | 0.0835 | 0.2481 | 0.6251 |
| Covered fold-0 slots | 0.0758 | 0.2694 | 0.7027 |

Degree-only AP exceeds prevalence for 14/15 diseases on covered fold 0. Parkinson disease is particularly striking (n=241, 16 positive): median target degree is 50.5 for positives versus 2 for negatives; AP=0.7259 and AUROC=0.9443. This is a retrospective association, not evidence of prospective clinical prediction or a causal role for degree.

![Degree-only AP versus prevalence](../results/target_benchmark/figures/01_degree_baseline.png)

![Class-specific mapping coverage](../results/target_benchmark/figures/03_coverage_by_label.png)

### Pooling under a fixed-graph null

| Method | Macro AP | Macro AUROC | Empirical 95% macro AP null interval | Empirical 95% macro AUROC null interval |
|---|---:|---:|---:|---:|
| Constant | 0.0758 | 0.5000 | — | — |
| Degree only | 0.2694 | 0.7027 | — | — |
| Drug popularity, max | 0.1611 | 0.6335 | — | — |
| Shared random drug, max | 0.1896 | 0.6613 | [0.1630, 0.2189] | [0.6204, 0.6990] |
| Shared random drug, top-3 | 0.2213 | 0.6760 | [0.1937, 0.2518] | [0.6335, 0.7180] |
| Shared random drug, mean | 0.0918 | 0.4989 | [0.0738, 0.1150] | [0.4435, 0.5527] |
| Shared random drug, adjusted max | 0.1020 | 0.4995 | [0.0843, 0.1244] | [0.4451, 0.5522] |

Random max pooling produces substantial discrimination without informative drug scores. Top-3 produces higher average null AP than max: paired macro difference +0.0317 (central 95% of paired null differences [0.0046, 0.0577]). Mean and adjusted max bring average null AUROC close to 0.5. Their AP remains above the constant baseline: finite-sample AP and inter-protein dependence affect the expected AP of random rankings, and a constant-score AP is not the expected AP of a random ranking. Mean pooling also has degree-dependent variance even when its expectation is constant.

The independent-edge random null yields AP 0.1830 for max versus 0.1896 for shared-drug max. The shared-drug null is preferable for inference because it respects the score identity across targets. These differences are descriptive; independent-edge and shared-drug draws are not paired at the individual score level.

![Macro null distributions](../results/target_benchmark/figures/02_pooling_null_distributions.png)

![Disease-specific mean null AUROC](../results/target_benchmark/figures/04_disease_null_heatmap.png)

### Exploratory circularity sensitivity

For 11 diseases with a single indication-bearing candidate node in our mapping, we excluded proteins targeted by any known indicated drug for that node. Four mappings remain unresolved by this heuristic. Across the same 11 diseases, the cohort changes from 2,776 slots (217 positive) to 2,722 (189 positive). Degree-only macro AP changes from 0.3167 to 0.2649, and AUROC from 0.7338 to 0.7137; macro prevalence changes from 0.0853 to 0.0767. This is a sensitivity analysis with changing eligibility and incomplete disease mapping, not a leakage-free evaluation. The mapping and cohort must be reconciled with §1.5 before model comparison.

## Interpretation and next analysis

The experiments establish that graph topology and aggregation alone can create substantial apparent predictive performance on this benchmark. They do not establish how much of any trained model's performance is attributable to degree, or whether ProtScape is beneficial. In §1.5, the group reports all-covered macro AP of 0.1879 for TxGNN and 0.1946 for TxGNN+ProtScape; our all-covered degree-only AP is 0.2373. These are not yet a controlled comparison (tie handling, exact score alignment, disease mapping and cohort membership still require verification). Our primary null results above are on covered fold 0, not all covered slots.

Next, import the ten raw A/C score files for seeds 1–5, verify raw node indices and DrugBank IDs against the mapping, require consistent candidate sets and score orientation, reproduce the original all-covered max/mean analysis, and evaluate both arms on matched all-covered and fold-0 cohorts. Recompute degree, popularity and random controls on each exact cohort and eligible drug set. Permute real drug scores within each disease, model and seed, preserving drug-score identity across targets; report an empirical null and observed-minus-null differences. A rank-based CDF correction is a sensitivity analysis, not automatically exact for finite populations or tied/dependent scores. Report paired C−A differences over the five training seeds, with disease-level results; do not use 500 permutations as independent model runs. Obtain actual train/validation indication splits to test exposure-specific pooling exclusions; even these exclusions do not eliminate training-graph exposure. The original protein folds are not equivalent to the model's drug–disease split. No triplet-level prediction claim is made.

## Reproduction and provenance

Input: `TargetBenchmark_results.zip`, containing Kuma jobs 5311402 (P0–P2) and 5311457 (P3–P6). Run `python common/scripts/target_benchmark/analyze_null_results.py TargetBenchmark_results.zip --out common/results/target_benchmark`. All six recorded cross-stage input hashes matched. We independently reproduced all 90 exported degree metric rows using scikit-learn and checked 338 per-disease summaries and 26 macro rows against 104,130 stored metric rows (no duplicate experiment keys). The original graph and NPZ files are not present in this results archive, so their original hashes and label derivation were not independently reverified; the underlying Monte Carlo score vectors were not saved, and the null metric rows were aggregated rather than re-evaluated from those vectors. Source scripts and output tables accompany this note. No original group files have been modified.
