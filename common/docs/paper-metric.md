# Per-disease metric of the CellAwareGNN article

Date: 2026-12-10. Prepares the evaluation of saved models with the metric described in the "Evaluation metrics" section of the article.
**Nothing was run on GPU**: the scoring script is written but not tested on a real model.

## Definition (article) and our choices where the article does not say

For each test disease with `k` test indications: those `k` drugs + `k` negative drugs drawn at random; AUPRC on this list of `2k`; mean over diseases. `indication` relation only.

| Point | Choice | Why / effect |
|---|---|---|
| **Negative pool** | all `drug` nodes of the graph (7,957), minus the drugs having an `indication` edge with that disease **in the full KG** (train ∪ valid ∪ test) | the article does not specify the pool. The union of the splits is the whole KG: the exclusion depends on neither the seed nor the split. Drugs that are contraindicated or `off-label` for the disease stay eligible (33,243 edges concerned in the KG); `--also-exclude contraindication "off-label use"` removes them. `--pool indicated` restricts to drugs having at least one indication. |
| **Draw** | `default_rng([negative_seed, draw, disease])`, fixed seed 0, 10 draws | same negatives for every model and every training seed (the test set is identical for the 5 seeds: the five `test.csv` are byte-for-byte identical). |
| **AUPRC** | `average_precision_score` (average precision), tied scores grouped | the article does not say whether it is the trapezoidal area. |
| **AP@K, Recall@K, MRR@10** | `AP@K = Σ P(i)·rel(i) / min(K, k)`; `Recall@K = positives in the top K / k`; `MRR@10 = 1/rank of the first positive` if ≤ 10 else 0; `K` capped at `2k` | for `k = 1` the list has 2 items: Recall@5 = 1 whatever happens. Tied scores are broken at random (fixed seed), and the `tie_pos_neg` column flags lists where a positive and a negative have exactly the same score. |
| **Direction** | `(drug, indication, disease)` and separately `(disease, rev_indication, drug)`, one pass each | the predictor replaces the disease embeddings in place (prototypes) relation after relation: a graph with both directions would mix the two. |
| **Random reference** | same lists, 30 uniform orderings per list, `RANDOM` row | places the models (for `k = 1`: 0.75). |

## Checked on the real data (CPU, no model)

Seed 1 test set: **1,165 diseases**, `k` = **2.82 ± 3.27** (standard deviation with ddof = 1), `k` max 34; article: 1,169 diseases, 2.8 ± 3.2.
3,280 test `indication` edges, all also present in the KG; 11,650 lists (10 draws); pool of 7,854 to 7,957 candidates per disease; no test positive among the negatives.

## Outputs (under `$CAGNN_ROOT/diagnostic/paper_metric/`)

- `rows_seed{s}.csv`: one row per (arm, direction, disease, draw): `arm, seed, direction, draw, disease, k, n_list, auprc, ap5, ap10, recall5, recall10, mrr10, tie_pos_neg`. `disease` is the PrimeKG node index (for disease subsets).
- `rows_random.csv`: the random ranking on the same lists.
- `pooled_seed{s}.csv`: pooled micro AUPRC recomputed on the same model (all relations, both directions, as in the logs), log value, difference. The negatives differ from those of training (drawn at random): a small difference is expected.
- `lists_seed{s}.txt`: number of diseases, mean and standard deviation of `k`, pool, parameters.
- `summary.csv` (`--aggregate`, CPU): per arm and direction, mean over diseases then draws, then mean and standard deviation over seeds.

## What is tested and what is not

**Tested** (`tests/test_paper_metric.py`, 22 tests, CPU): toy cases computed by hand (AUPRC 5/6, Recall@5, AP@5, MRR@10); agreement with scikit-learn on 200 lists with many ties; a random model with `k = 1` gives 0.75 (exact enumeration, Monte Carlo, and on 2,000 diseases); negatives with no known indication and no test positive, identical whatever the disease order; an oracle gives 1; all-equal scores give 0.5; a missing pair is an error. Model discovery, log reading and aggregation were run on CPU.

**Not tested**: loading and scoring on a real model (no GPU, session memory limited to 8 GB): strict `load_state_dict` for D, J, K, the predictor pass on the evaluation graph, the guard on the number of queried nodes, and the recomputation of the pooled AUPRC.
