# Indirect therapeutic target prediction: result index (P0–P12)

This analysis converts the team's exported drug–disease scores into protein–
disease scores using the drug–protein target graph. It is complementary to the
direct disease-aware target predictor under KG-Bench.

| Phase | Question | Results / methods |
|---|---|---|
| Initial investigation | Data extraction, mapping and synthetic integration | [Exploratory scripts](../../exploratory/initial_target_pipeline/README.md) |
| P0–P6 | How much can topology and random drug scores explain? | [Structural bias analysis](../../docs/pooling_bias_analysis.md), [tables](tables/) |
| P7–P9 | Does real pooled signal exceed degree-stratified and global nulls? | [Final P0–P8 analysis](../../docs/target_benchmark_final.md), [P7](p7/), [P8](p8/), [figure](figures/pooling_robustness.pdf) |
| P10–P11 | Can learned pooling exploit score and graph information? | [Methods](../../scripts/target_benchmark/learnable_pooling/README.md), [aggregate results](learnable_pooling/) |
| P12 | How much information is disease-general versus specific? | [Methods and results](../../docs/target_benchmark_P12.md), [outputs](p12/), [figure](p12/disease_specificity.pdf) |

P0–P9 use the original ProtScape per-disease folds; P10–P12 use shared protein
folds. Direct target predictions use the same shared assignment but include
uncovered proteins, so direct/indirect aggregate AP values are not a matched
comparison. The primary P10–P11 result is 0.3077 macro AP for gated attention
on the covered shared test fold. P12 identifies a disease-general prior and
finds a positive but uncertain additional gain from matched disease scores
(0.3294 vs 0.3043 AP with a matched background and wrong-disease control).
P12 is an exploratory logistic model extension selected after earlier test
analysis, not a confirmatory superiority result. No personal identifiers,
individual labels or per-protein predictions are committed.
