# Branch C: topology-aware drug-to-protein target prediction

Contributor: Ammar Khobieh (CS-433, Fall 2026). This downstream contribution is complementary to the existing team pipelines; it does not replace or retrain them.

- Ghali's score export: [`../results/pool/`](../results/pool/), read-only input. A/C = original/ProtScape-initialized TxGNN.
- Yanni's shared folds: [`../../KG-Bench/results/disease_aware/shared_folds.json`](../../KG-Bench/results/disease_aware/shared_folds.json), read-only input. Direct disease-aware models remain in KG-Bench.
- Our P0-P9: [structural robustness analysis](target_benchmark_final.md) and [reproduction guide](../scripts/target_benchmark/README.md). Original release folds.
- Our P10-P11: [learnable drug-evidence aggregation](../scripts/target_benchmark/learnable_pooling/README.md), with [aggregate outputs](../results/target_benchmark/learnable_pooling/). Shared protein folds.

P10-P11 trains a distinct indirect protein-disease predictor using bags of drug evidence; the direct disease-aware predictor pools cellular protein representations. The same fold assignment does not guarantee identical candidate coverage. An exact matched comparison requires individual predictions on the common population.

On the covered shared fold 0, macro AP is 0.2420 for degree alone, 0.2520 for fixed C top-3, 0.2934 for combined logistic, and 0.3077 for combined gated attention. The gain of attention over logistic is not established by the descriptive disease bootstrap. Combined A+C does not isolate a ProtScape effect. These are exploratory experiments; upstream TxGNN exposure is not excluded. No raw scores, individual labels, weights or copied shared fold files are introduced here. Full P8 null arrays stay in separate archives, in accordance with the existing ignore rules. P0 labels and raw release/graph inputs must be obtained separately.

No upstream code, existing README, global requirements or report files are changed. AI assistance was substantial in code development, debugging, analysis and drafting; authors must verify and disclose their actual use in the report.
