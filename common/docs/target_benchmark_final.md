# Structural robustness of drug-to-protein therapeutic target prediction (P0–P8)

## Question and design

Does drug-to-protein aggregation convey score-specific information beyond the topology of the drug–target graph, and does mean-pooled ProtScape initialization add measurable value to TxGNN? This is a protein–disease benchmark, not a direct drug–disease link-prediction evaluation. We use 15 released ProtScape therapeutic target datasets and the group's exported PrimeKG drug–target and indication edges. The primary evaluation is the covered original ProtScape fold 0 (3,933 protein–disease observations, 272 positives); macro-average over diseases, then five model seeds. The held-out proteins are not necessarily held out in TxGNN. A is Xavier-initialized TxGNN; C initializes covered protein nodes with mean-pooled ProtScape representations. Ten saved raw score files contain 1,193,550 scores. No new training is performed.

## Methods

Only `drug_protein` edges with `display_relation=target` define the neighborhoods. We use the exported node IDs and verify the 16,380 target and 9,388 indication associations against the P0 extraction. P0–P6 provide coverage, degree-only, drug-popularity and Monte Carlo null baselines. For P7, we reproduce all 600 original per-disease model/pooling/population results, including the original randomized tie treatment. For new analyses use threshold-grouped average precision (AP) and tie-averaged AUROC. Aggregate raw scores by maximum, arithmetic mean, mean of the largest min(3,n) scores, or upper empirical CDF of the maximum raised to the number n of connected drugs. The last is motivated by the iid uniform maximum CDF x^n, but with empirical ranks it is an approximation, not an exact finite-population correction or calibrated therapeutic probability.

For P8, permute the 7,957 drug scores within each disease, 500 repetitions, using a common permutation for all 10 score vectors per disease and replicate. The second null permutes only within drug target-degree bins 0,1,2–3,4–7,8–15,16–31,>=32. This preserves the graph, labels, score distributions and coarse degree-score associations for the stratified null. Macro-average first over diseases and seeds, then compare to the null distribution with one-sided Monte Carlo p=(1+#null>=observed)/501. Holm adjustment separately for the eight AP contrasts in each null family on fold 0; the analogous restricted-fold family is an additional exploratory analysis (minimum adjusted p=.1118 global, .2874 stratified). Seed-level paired t intervals and exact sign-flip tests characterize A/C differences conditional on the benchmark; the exchangeability assumption is not guaranteed, and 5 seeds give limited power. Null intervals are not trained-model confidence intervals. Disease bootstrap is descriptive only because diseases can share proteins. No pooling rule is selected using fold 0.

## Main results

Degree-only fold 0 AP=.2694, AUROC=.7027, macro prevalence=.0758. Shared-drug uniform random scores yield AUROC=.6613 (max), .6760 (top-3), .4989 (mean), .4995 (adjusted max). This demonstrates pooling-induced discrimination under the null; AP need not equal prevalence in finite samples. On real scores:

| Pooling | A AP | C AP | C global null AP | C stratified null AP | C−A AP |
|---|---:|---:|---:|---:|---:|
| Max | .2198 | .2258 | .1891 | .1947 | +.0060 |
| Mean | .1090 | .1173 | .0877 | .0938 | +.0083 |
| Top-3 | .2383 | .2446 | .2204 | .2252 | +.0063 |
| Adjusted max | .1340 | .1385 | .1045 | .1125 | +.0046 |

Degree-only exceeds every mean pooled-model AP (not every AUROC). The global null is exceeded after Holm for max and adjusted max in both arms, and mean in C. Only C max remains significant under stratification (adjusted p=.0479), an exploratory result. All four seed-level paired AP intervals span zero; no statistically established gain from ProtScape. Adjustment reduces positive degree association but introduces a negative correlation on actual scores, so is not a validated debiasing solution.

Removing proteins targeted by any known indication drug for the selected disease gives 3,879 observations and 244 positives, AP=.2314 for degree-only and .1778 for C max; C max global excess drops .0367→.0122. No restricted AP test survives the additional exploratory Holm adjustment. This restriction changes the candidate and label distribution, and does not establish train/test disjointness. Exact TxGNN training/validation indication membership is unavailable. All results are conditional on supplied predictions, graph, disease mapping and covered proteins; no clinical validity or causal biological novelty is established.

## Reproduction and artifacts

See `../scripts/target_benchmark/README.md`. P0–P6 historical report `pooling_bias_analysis.md`; phase-specific P7/P8 notes in this directory. Tables in `../results/target_benchmark/`; full aggregate null arrays are archived separately (see reproduction README); final compact figure `figures/pooling_robustness.pdf` within that directory. Per-protein labels and scores are intentionally excluded. Original release and exact raw graph must be obtained separately. The full report is not replaced by this contribution. No new experimental results for other team members are inferred.
