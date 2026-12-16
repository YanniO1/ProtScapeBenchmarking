# P7 — observed drug-to-protein pooling analysis
Historical phase record: see target_benchmark_final.md for the consolidated P0–P8 conclusions. Raw protein scores are not included in the repository overlay.

Executed on the supplied `ProtScapeBenchmarking-main(2).zip` and `TargetBenchmark_results.zip` snapshots, using the exported PrimeKG tables and P0 label/fold extraction. No new model training.

## Reproduce

Extract both input archives, then run (adjust paths if needed):

```bash
python p7_observed.py \
  --pool ProtScapeBenchmarking-main/common/results/pool \
  --p0 P0_P2_20261213_152946_2420999 \
  --out p7_results
```

Versions used: Python environment with numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0. No GPU required. P0 labels are derived from the original release; the raw NPZ files were not independently reopened in this step. The two edge tables match P0 exactly. File hashes in audit.json. The released score identifiers and Ghali's selected disease nodes determine the matched mapping (not the previous 11-disease unique-indication mapping restriction).

## Protocol

- A: original Xavier-initialized TxGNN; C: mean ProtScape initialization. Five supplied seeds each; all 15 diseases, 7,957 drugs per disease.
- Reproduction: max and mean pooling on all covered and indication-restricted covered proteins, with original RNG seed 0 and disease/label ordering for random tie breaking. All 600 per-disease rows reproduce both AP and AUROC within 1.2e-16.
- New evaluation: use sklearn threshold-grouped AP and tie-averaged AUROC throughout. Max, arithmetic mean of raw scores, top-3 mean (all available if degree <3), and empirical-CDF-adjusted max (upper ranks divided by the 7,957 drug universe, raised to protein drug degree). Scores uncalibrated. Upper-rank handling is conservative for ties; the power correction is an iid approximation, not an exact finite-population permutation CDF.
- All, clean, fold0, and fold0_clean are covered-only. Clean excludes proteins targeted by any known indication drug for the selected disease node; not evidence of train/test leakage elimination. Fold0 is held out in the ProtScape task, not necessarily in TxGNN training.
- Macro average over diseases per seed; then summarize five seeds. Spearman correlation between score and protein degree is descriptive. Baselines calculated on exactly the same populations.

## Main findings (fold0)

Degree-only AP 0.269402, AUROC 0.702749; prevalence 0.075753. A/C AP: max 0.219790/0.225776, mean 0.108975/0.117294, top3 0.238292/0.244612, adjusted max 0.133952/0.138527. Degree-only exceeds all mean APs, but C top3 AUROC 0.706364 slightly exceeds degree-only AUROC. Adjustment changes degree-score correlation from positive to negative and reduces AP. Cannot conclude correction improves biological validity from these observations alone.

## Outputs and limitations

`reproduction_*` verifies Ghali's results; `observed_*` contains new metrics; `baselines_*` contains matched no-model references; `protein_scores.csv.gz` is a private working output for downstream analysis (contains release-derived labels; verify redistribution terms before committing). `paired_seed_exploratory.csv` records exploratory paired t intervals over five seed-level macro differences, conditional on the supplied datasets. All fold0 AP intervals include zero. These are not corrected for multiplicity and do not substitute for P8 permutation tests. No pooling rule is selected using fold0 performance. The permutation null preserving the actual scores and graph is still pending. The supplied data lack exact training/validation indication-edge membership. Do not infer clinical efficacy or absence of leakage.
