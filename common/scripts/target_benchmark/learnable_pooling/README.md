# P10–P11 — Learnable drug-to-protein evidence aggregation

Exploratory extension of the P0–P9 structural-bias investigation. Uses the actual drug-level scores from `ProtScapeBenchmarking-main(2).zip`, P0 label extraction from `TargetBenchmark_results.zip`, and the exact `KG-Bench/results/disease_aware/shared_folds.json` included in the repository. No retraining of upstream TxGNN or ProtScape. All 13 P7 input hashes match. The shared assignment covers all 2,104 original genes; after excluding proteins without drug-target neighbors, there are 23,553 pairs, 1,621 positives, 1,993 genes, 159,854 bag instances, and 15 diseases. All fold-specific row and positive counts match the supplied plan before filtering. The original P7 release-fold APs are not directly comparable to the new shared-fold APs.

## Reproduction

Extract the two source archives and adapt paths. Run each command with Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and PyTorch 2.10.0 CPU. No GPU. Use one BLAS thread, e.g. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (Bash). The arguments are required. The script writes aggregate metrics only.

```bash
# Run from the repository root. P0 is the validated external extraction.
R="$PWD"
P=/path/to/P0_P2_20261213_152946_2420999
S="$R/common/scripts/target_benchmark/learnable_pooling"
W="$HOME/protscape_target_work/learnable_pooling"
mkdir -p "$W"
python -m pip install -r "$S/requirements.txt"
python "$S/learnable_pooling.py" --pool "$R/common/results/pool" --p0 "$P" --folds "$R/KG-Bench/results/disease_aware/shared_folds.json" --out "$W/results" --epochs 12 --mode seen
python "$S/learnable_pooling.py" --pool "$R/common/results/pool" --p0 "$P" --folds "$R/KG-Bench/results/disease_aware/shared_folds.json" --out "$W/lodo_results" --epochs 12 --mode lodo
python "$S/learnable_pooling.py" --pool "$R/common/results/pool" --p0 "$P" --folds "$R/KG-Bench/results/disease_aware/shared_folds.json" --out "$W/restricted_results" --epochs 12 --mode restricted_train
python "$S/summarize.py" --root "$W"
```

## Feature engineering

For each disease and each upstream seed, rank all 7,957 drug scores with average ranks divided by 7,957. Average the five ranks separately for A (original TxGNN) and C (ProtScape-initialized TxGNN). The two features are ensembles, not independent seed replications. No labels are used in the rank transform; this is transductive within each available drug universe. Each drug instance has log1p target-degree, log1p count of indications for other disease nodes (queried disease node excluded), A rank, C rank. Protein degree is log1p of unique target-linked drugs. For logistic models: topology = protein log-degree plus mean and max of both drug topology features; each score arm = max, mean, top-three mean, adjusted max (upper CDF rank of ensemble max to the power of protein degree). Standardization fitted only on training pairs. Raw degree, prevalence and fixed score rules evaluated on matched populations. No protein ID or disease ID is supplied as a feature.

## Models and training

`log_*`: L2 logistic regression, C in {0.01,0.1,1}, chosen by validation macro AP. `deep_*`: shared 2-layer ReLU instance encoder with 16 hidden units, mean aggregation. `att_*`: same encoder, 16-dim tanh/sigmoid gated attention with softmax over instances, 16-unit ReLU head. Topology-enabled variants concatenate protein log-degree to the aggregated embedding. Neural optimizer AdamW lr 0.003, weight decay 0.001, batches approximately 1024 bags, positive-weighted BCE (negative/positive ratio on training only), 12 epochs, choose checkpoint by validation macro AP every 2 epochs. Initialization/shuffle seed 100+validation fold. Counts divided by 3, score percentiles transformed to [-1,1]. No model checkpoints or per-protein predictions released. Synthetic order-invariance test of mean and attention aggregators passed within 1e-6; not a biological validation. Architecture/hyperparameters chosen for exploratory CPU feasibility, not exhaustive search. Five rotations have overlapping training sets and shared test, so their SDs are descriptive, not independent trials.

## Evaluation protocols

- Seen: shared fold 0 test; rotate 1–5 as validation; remaining four training. Same gene never spans train, validation and test. 14 learned configurations × 5 rotations = 70.
- LODO: hold out all rows of each disease from fitting and validation, test its fold-0 proteins; fold 1 validation across other diseases, 2–5 training. 7 learned configurations × 15 diseases = 105. This is held-out **downstream label supervision**, not a disease unseen by upstream TxGNN. No full five-fold LODO rotation due scope/time.
- Restricted evaluation: drop every protein–disease pair with a target-linked drug known to be indicated for the queried disease node; 3,882 test pairs (255 positives). Evaluate the seen models on this subset.
- Restricted training sensitivity: also restrict training and validation pairs; 8 learned configurations × 5 rotations = 40; evaluate on both test populations. Restriction cannot establish absence of leakage: exact upstream train/validation/test indication edges not available. Other indication features may still encode related diseases. No clinical interpretation.

AP (sklearn threshold grouping) and AUROC macro averaged over 15 diseases, then over validation rotations for seen/restricted training. LODO summaries are averages over diseases (SD across diseases). Descriptive paired bootstrap uses 10,000 resamples of 15 disease-level AP differences after averaging rotations, seed 433. Diseases share proteins and are biologically related; intervals do not establish independent-population inference or corrected significance. No multiplicity correction, exploratory contrasts. The test population was previously inspected in P0–P8 (and shared folds overlap those rows), so none of these results are confirmatory. Do not select a model for a claim of prospective discovery solely on these results.

## Main results

Seen shared fold 0: degree 0.2420 AP; C top3 0.2520; topology attention 0.2648; attention topology+A 0.2851, topology+C 0.2867, topology+A+C 0.3077 (AUROC 0.7568); logistic topology+C 0.2935, topology+A 0.2821. Combined attention also has highest mean validation AP among tested learned configurations, but its advantage over combined logistic is not established by the descriptive paired bootstrap. Direct ProtScape effect A vs C must be isolated by matched comparisons; combined A+C gains can reflect complementarity and extra feature capacity. On restricted test after restricted training, combined attention AP 0.2680 vs degree 0.2146. LODO AP logistic topology+C 0.2857 vs topology only 0.2423, attention topology+C 0.2762 vs topology-only attention 0.2432. Direct Yanni results have the same shared protein assignment but include uncovered pairs; no exact matched per-protein direct comparison possible from his aggregate tables. No attention weight interpretation as causal drug importance. Degree dependence persists and learned aggregation is not a fairness guarantee.

## Files

`learnable_pooling.py` training and evaluation; `summarize.py` completeness audit and bootstrap; `results/`, `lodo_results/`, `restricted_results/` per-disease metrics, validation configs, summaries, input SHA-256; `all_protocols_summary.csv`, `paired_disease_bootstrap.csv`, `completion_audit.json`. No raw drug scores, individual labels, gene assignments, or weights included. No GitHub changes made. The three runs were executed with the supplied data, not reproduced end-to-end from a fresh environment.

Committed aggregate outputs: [`common/results/target_benchmark/learnable_pooling/`](../../../results/target_benchmark/learnable_pooling/), relative to repository root. Reproduction writes to the external work directory, not the committed output folders.
