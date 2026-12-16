# Initial target prediction investigation (exploratory)

This directory preserves the initial work by Ammar Khobieh that preceded the
15-disease target benchmark merged in PR #1. It is deliberately separate from
the final evaluation code: it is an engineering and feasibility record, **not
an additional set of validated biomedical results**.

## Why this work was done

The first plan was to investigate TxGNN's random-split drug–disease benchmark
and use its scores to prioritize proteins. The upstream pretrained checkpoint
was not accessible during the investigation. The route was therefore split
into two independent tasks: examine/validate the raw graph mapping and score
aggregation, and attempt to recover a runnable TxGNN environment. Parkinson
disease was used as the first example before generalizing to 15 therapeutic
target benchmarks.

The raw PrimeKG inspection identified the grouped Parkinson disease node
(MONDO:0005180, original raw index 28547), separated target annotations from
other drug–protein interactions, and investigated duplicate edges and
overlapping drug–disease relation types. The original extraction recorded
25,653 drug–protein association records, of which 16,380 were target records
(5,690 drugs and 2,836 proteins in the target-only mapping). The initial
Parkinson extraction contained 72 drug association records, 27 distinct
indicated drugs and 104 protein association records. These are historical
snapshot counts, not model-performance metrics or ground-truth target labels.

We generated one Gaussian logit per mapped drug (seed 42) and transformed it
with a sigmoid. The original integration test mapped all 5,690 synthetic drug
scores to all 2,836 mapped proteins, retaining 16,380 scored pairs. Pooling
integrity checks passed. This establishes that the input/output join worked
for that synthetic run; it does **not** establish predictive value. Shared
drug scores can rank multiple connected proteins highly, motivating the later
degree-sensitive baselines. A simple iid uniform-score simulation illustrates
the expected maximum, degree / (degree + 1), before the graph-consistent null
models in P3–P6.

## Files and their roles

| Script | Role |
| --- | --- |
| `inspect_zenodo.py` | Inspect archive member metadata, locally or via HTTP range requests, without extracting embeddings. |
| `inspect_parkinson.py` | List possible Parkinson nodes and their sources in raw PrimeKG. |
| `inspect_primekg.py` | Extract association tables, relation inventory and Parkinson candidate sets. |
| `audit_primekg_duplicates.py` | Audit same-orientation duplicates and overlap across indication, contraindication and off-label use. |
| `analyze_target_coverage.py` | Restrict the extracted mapping to target edges and summarize coverage/degree/known-indication overlap. |
| `generate_synthetic_drug_scores.py` | Generate reproducible, explicitly synthetic scores in the prototype CSV schema. |
| `pool_drug_scores.py` | Pool one disease's scores with max, mean, top-3 and a smoothed empirical-CDF degree adjustment. |
| `analyze_pooling_bias.py` | Illustrate iid null-score behavior across selected bag sizes, including noisy-OR. |
| `test_smoke.py` | Exercise the complete CPU chain on a small generated fixture with no external downloads. |

## Run the prototype

Python 3.9+; standard library only. Run these commands from the repository
root using Bash. Actual data are not included; keep outputs outside the Git
working tree. Obtain the raw PrimeKG file and original ProtScape release from
their authorized sources. The original raw PrimeKG used for the later P0
analysis has SHA-256
`0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69`.
Do not assume the initial counts will hold for a different release.

```bash
S=common/exploratory/initial_target_pipeline
W="$HOME/protscape_initial_work"
KG=/path/to/kg.csv
RELEASE=/path/to/Protscape_release_final.zip
mkdir -p "$W"

# Offline smoke test first.
python "$S/test_smoke.py"

# Optional local release inspection (does not extract large files).
python "$S/inspect_zenodo.py" --archive "$RELEASE" --out "$W/release_inventory"
# Historical HTTP range alternative: use --remote in place of --archive
# if the endpoint supports ranges. It was not live-tested in this packaging pass.

python "$S/inspect_parkinson.py" --kg "$KG"
python "$S/inspect_primekg.py" --kg "$KG" --out "$W/extracted"
python "$S/audit_primekg_duplicates.py" --kg "$KG" --out "$W/audit"
python "$S/analyze_target_coverage.py" --input "$W/extracted" --out "$W/targets" --strict-snapshot
python "$S/analyze_pooling_bias.py" --degrees "$W/targets/protein_target_degree.csv" --strict-snapshot
python "$S/generate_synthetic_drug_scores.py" --mapping "$W/targets/drug_protein_target_only.csv" --out "$W/synthetic" --strict-snapshot
python "$S/pool_drug_scores.py" --scores "$W/synthetic/parkinson_drug_scores.csv" --mapping "$W/targets/drug_protein_target_only.csv" --output "$W/synthetic/parkinson_protein_scores.csv"
```

Use normal Python execution (not `python -O`) to retain the original
assertion-based snapshot and pooling checks. The `--strict-snapshot` option
retains original count assertions; omit it only when intentionally exploring a
different graph, not to hide discrepancies. Inspect any differing disease
nodes or mapping semantics before interpreting outputs.

The score generator produces `model=synthetic`, `indication_status=unknown`;
the pooler must reject these scores under the historical `exclude_known`
protocol. That protocol excludes only verified training and validation
indications (not all known indications). It is distinct from the restricted
evaluation in P7–P11. The experimental adjusted score is based on a smoothed
rank CDF raised to the number of scored drugs; it is not a calibrated
probability, and its iid assumptions fail in the presence of correlated
scores. No AUROC/AP evaluation is performed in this prototype.

The raw duplicate audit follows the first observed endpoint orientation for
each relation and keys by type and ID rather than by source; it is an
exploratory record audit, not proof that train/test leakage is absent.
Likewise, known-indication candidates and direct graph associations are
potentially circular and should not be used as independent evaluation labels.

## Initial TxGNN feasibility work


### Access to pretrained TxGNN checkpoints

The pretrained TxGNN checkpoints linked in the official
repository were hosted on Google Drive but were not
accessible during our investigation. We contacted the
authors to request access and simultaneously investigated
the feasibility of retraining TxGNN on Kuma.

While access remained unresolved, we developed and
validated the drug-to-protein aggregation pipeline
independently using synthetic scores, before integrating
the real predictions generated by our team's later
TxGNN implementation.

The separate December 8 recovery runs attempted to install compatible
PyTorch/DGL versions, repair CUDA library lookup, prepare/reuse the raw graph,
and run a bounded random-split training pilot on Kuma followed by full
training only if the estimated runtime fit the allocation. H100 access was
denied for the academic QoS; DGL wheel retrieval hit TLS failures and the
initial L40S request exceeded the eight-CPU-per-GPU limit. The recovered
three training scripts are byte-identical. The latest Slurm script reduced
the request from 16 cores/64 GB to 8 cores/44 GB. No successful training
result or valid raw model predictions from these attempts are asserted here.
The actual final results rely on the team's later score export. Because the
recovery scripts are duplicate, environment-specific and lack validated
outputs, they are not included in this contribution; their hashes are
recorded in `provenance.json`.

## Relation to the final repository

- For the final model training and real score exports, use
  [TxGNN](../../../TxGNN/README.md) and
  [the score export documentation](../../results/pool/README.md).
- For scientific target prioritization experiments, use
  [the P0–P11 reproduction instructions](../../scripts/target_benchmark/README.md)
  and [the final analysis](../../docs/target_benchmark_final.md).

The original eight scripts were recovered from Kuma and adapted to use explicit
CLI paths, UTF-8 CSV handling and optional snapshot checks. The local archive
option and stricter target-only guard were added; the pooling formulas,
default random seeds and underlying exploratory logic were preserved.
Original file hashes and base repository commit are recorded in
`provenance.json`. No large graph, release archive, model weights, synthetic
prediction output, or patient data are committed. Only the offline fixture
test was rerun during this portability pass, not the full graph or remote
training. The real-score P0–P11 pipeline remains unchanged.
