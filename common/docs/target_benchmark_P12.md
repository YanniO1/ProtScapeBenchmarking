# P12: does indirect pooling use disease-specific evidence?

## Motivation and design

P10–P11 found that learnable score aggregation improves target ranking over
topology alone. A remaining confound is that diseases share therapeutic
targets, drug popularity and upstream knowledge graph evidence. The score of
a drug for the queried disease may therefore be useful because it encodes a
general drug/target prioritization signal rather than because it is specific
to the requested disease. P12 asks whether the correct disease score provides
additional information after accounting for this general signal.

We reuse the exact P0 labels, ten original prediction files, two exported graph
tables and Yanni's shared protein folds. All 13 input hashes match the P10
audit, including the exact shared-fold bytes in the Dec 16 GitHub snapshot.
Before comparing new conditions we reproduced the 50 matched P10 macro
AP/AUROC rows (degree and four topology/logistic models, two evaluation
populations, five validation rotations) to floating-point precision.

No upstream models or embeddings are retrained. As in P10, rank scores
within each disease/seed and average ranks across the five seeds, separately
for A (Xavier TxGNN) and C (mean ProtScape-initialized TxGNN). Pool the same
four per-arm features (maximum, mean, top-3 mean, empirical maximum adjustment)
and the same five graph topology features. The primary learned models are
logistic regression with standardization fit on training rows and C in
{0.01, 0.1, 1} chosen using validation macro AP. Fit each control independently,
rather than evaluating a correct-score-trained model on shifted features.

Evaluation follows the same protein-disjoint shared folds: fold 0 is test,
one of folds 1–5 is validation and the other four training. The covered test
contains 3,934 protein–disease rows (278 positives); the restricted test
contains 3,882 (255 positives), excluding proteins hit by a known indication
drug for the selected disease node. Training is on the full covered training
folds (this is not the separately restricted-training protocol). AP and AUROC
are macro-averaged over 15 diseases and five rotations on the same test set.

## Score-identity controls

- **Correct:** the queried disease's A and/or C scores (exact P10 replication).
- **Wrong donor:** assign each disease a different disease's whole score vector,
  aligned by drug node. Perform all 14 nonzero cyclic shifts over sorted
  disease IDs, so each disease has every other disease as its donor exactly
  once. A and C shift together. Each shift uses its own trained model.
  This preserves the joint drug-score structure and score vector distribution
  of the donor, but removes the intended disease identity.
- **Other-14 average:** per drug and arm, average the 14 other disease score
  vectors before aggregation. This excludes the query and smooths generic
  evidence across diseases. Rank-CDF summaries are recomputed after averaging.
- **Other-14 + one donor:** exploratory follow-up after inspecting the
  other-14 result; concatenate its eight A+C summaries with the eight
  summaries of the true or shifted donor and the fixed five topology features.
  The wrong donor is included in the other-14 average, whereas the correct
  donor is not; this can advantage the correct condition through reduced
  redundancy. Therefore the following stricter comparison is central.
- **Matched other-13 background:** for every query/donor pair, average the 13
  disease vectors excluding **both** the queried disease and that donor.
  Fit (i) topology + this background, (ii) the same background + correct
  disease, or (iii) the same background + wrong disease. In (ii) and (iii)
  feature dimensions, background score vectors, query topology, target
  mappings, labels and folds are identical. Both appended donor vectors are
  absent from the shared background. Average results across the 14 paired
  donor assignments, 15 diseases and five validation rotations. The 14
  shifts are exhaustive balanced controls, not independent random draws or
  a calibrated permutation significance test.


## Results

Macro AP; identical covered and restricted test rows for every condition.
"Wrong donor" results average each of the 14 separately fitted donor assignments.

| Predictor | Covered AP | Restricted AP |
|---|---:|---:|
| Protein degree | 0.2420 | 0.2146 |
| Logistic, topology only | 0.2462 | 0.2177 |
| Logistic, topology + A correct | 0.2821 | 0.2390 |
| Logistic, topology + C correct | 0.2935 | 0.2517 |
| Logistic, topology + A+C correct | 0.2934 | 0.2515 |
| Logistic, topology + A+C wrong donor (mean) | 0.2592 | 0.2288 |
| Logistic, topology + other-14 A+C average | 0.3047 | 0.2688 |
| Logistic, topology + other-14 average + true A+C | 0.3340 | 0.2925 |
| Logistic, topology + other-14 average + wrong A+C (mean) | 0.3032 | 0.2677 |
| Matched other-13 background only | 0.3044 | 0.2686 |
| Matched other-13 background + wrong A+C (mean) | 0.3043 | 0.2690 |
| Matched other-13 background + true A+C (mean) | **0.3294** | **0.2886** |

The generic other-14 average alone exceeds the original combined logistic
pooling AP (0.3047 vs 0.2934). However, adding the correct score vector to
the identical, disjoint other-13 background improves macro AP by 0.0251
compared with adding the wrong vector of the same size (9/15 diseases
improved, descriptive paired disease-bootstrap interval [-0.0081, 0.0584]).
On the restricted subset the gain is 0.0196 (8/15 diseases improved,
interval [-0.0153, 0.0574]). Both intervals span zero. Compared with the
matched background alone, gains are 0.0250 and 0.0199 respectively
(also uncertain). Corresponding covered AUROC is 0.7838 for the matched
correct-donor model vs 0.7765 for the wrong-donor model; restricted AUROC
0.7741 vs 0.7687. The P10 true A+C logistic AUROC was 0.7380.

Together these controls suggest a substantial disease-general signal:
using only other diseases does not eliminate ranking performance. The
positive matched differences are consistent with complementary
disease-specific information, but do not establish it conclusively.
The raw 0.3340 AP is from the less strictly matched, post-hoc other-14
extension; prefer the matched 0.3294 comparison in the report. Neither is
a prospective model-selection estimate.

The low-degree stratification is a secondary descriptive result. In the
covered test fold there are 1,322 degree-1 rows (70 positives), 1,642 degree
2–5 rows (61 positives) and 970 degree >=6 rows (147 positives). Within-degree
macro AP uses only diseases with both classes (12, 13 and 15 respectively).
For degree 1, the degree-only score is constant (AP 0.0727), but topology-only
logistic reaches 0.3216, correct A+C 0.2278 and other-14 A+C 0.3950.
For degrees 2–5, correct A+C exceeds other-14 scores (0.1762 vs 0.1081);
for degree >=6, they are similar (0.3869 vs 0.3806). Sparse positives and
different evaluable disease sets limit comparison across strata. This
does not demonstrate that bias against low-degree or understudied proteins
has been removed.

The figure and aggregate tables are under
[results/target_benchmark/p12](../results/target_benchmark/p12/).
The primary and matched follow-up runs completed in 35.9 and 33.8 seconds
respectively after launch in this CPU environment (530 learned
configurations total including both analyses). No new GPU jobs were required.

## Reproduce

Run from repository root; obtain the original P0 extraction from
`TargetBenchmark_results.zip` or regenerate it as in
[the P0–P11 README](../scripts/target_benchmark/README.md). Keep the original
labels and raw outputs outside Git. With Python 3.12.16, NumPy 2.3.5,
pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl; matplotlib
3.10.8 for the plot. CPU only (no PyTorch dependency).
 
```bash
R="$PWD"
S="$R/common/scripts/target_benchmark"
P=/path/to/P0_P2_20261213_152946_2420999/benchmark_proteins.csv
W="$HOME/protscape_target_work/p12"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$S/p12_disease_specificity.py" --repo "$R" --labels "$P" --out "$W"
python "$S/p12_matched_background.py" --repo "$R" --labels "$P" --out "$W"
python "$S/p12_plot.py" --results "$W" --out "$W/figures"
```

Both analysis scripts write aggregate-only outputs. The first writes a parity
audit and fails if the P10 matched macro AP/AUROC entries differ by more than
1e-5. Input hashes of all non-fold files are enforced; fold identity is
checked by the fold-specific counts and verified through original P10 metric
parity. The actual run used the exact original fold file bytes. The second
uses the same loader and the first script's input definitions on its own
matched-background audit. No data were copied into this contribution beyond
aggregate tables and the plotted results.

## Limitations

Other-disease scores are still model outputs trained on the biomedical graph.
They may encode generally druggable proteins, shared mechanisms/indications,
drug popularity, annotation bias or upstream exposure. They are not a
biologically irrelevant or leakage-free null. The restricted evaluation does
not establish independence from upstream training or known related disease
indications. The reference topology still includes the query-conditioned
other-disease indication count; that feature is held fixed in all contrasts.
The shared protein test fold was inspected during earlier exploratory work;
the conditional background experiments were selected after inspecting the
first control; no result is a confirmatory test. Donor shifts, overlapping
rotations and related diseases are not independent replications. Any
bootstrap interval below is descriptive (resampling disease-level differences
after averaging shifts/rotations), not a corrected hypothesis test.
P12 only examines the logistic summarization route; it does not validate the
attention model or establish a specific benefit of cellular context.
