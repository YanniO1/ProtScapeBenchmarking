# Pooled route: the scores before pooling, and what you need to pool them differently

TxGNN scores drug → disease; ProtScape's benchmark asks for a score per protein. This folder holds the
drug-level predictions **before** any pooling, so a different pooling rule can be tried on the same
predictions without a GPU, without reloading a model and without rebuilding the knowledge graph.

The numbers our own rules produce are in [`../report.md`](../report.md) §1.5; the code that produced them
is [`TxGNN/scripts/score_pairs.py`](../../../TxGNN/scripts/score_pairs.py) (GPU, writes the scores) and
[`TxGNN/pool_targets.py`](../../../TxGNN/pool_targets.py) (CPU, pools and grades).

## Files

| file | rows | what it is |
|---|---|---|
| `scores_{A,C}_{1..5}.csv.gz` | 119,355 each | the raw predictions: 15 diseases × 7,957 drugs, one file per arm and seed |
| `pooled_scores_{A,C}_{1..5}_{max,mean}.csv` | 15 each | our pooled per-disease results, max and mean rules |
| `pooled_{popularity,random}_max.csv` | 15 each | the two no-model references, pooled the same way |
| `summary_AC.txt` | 20 lines | per-seed digest: `rule arm seed auprc_all auprc_clean` |
| `targets.csv` | 16,380 | drug → protein target edges: `drug_node, drug_id, gene_node, gene_symbol` |
| `indications.csv` | 9,388 | indication edges: `disease_node, drug_node, drug_id` |

`scores_*.csv.gz` columns: `disease_id, mondo, disease_node, drug_node, drug_id, score`. `score` is the
raw model output, usable for ranking **within** one disease; it is not calibrated and its absolute value
is not comparable across seeds.

`targets.csv` and `indications.csv` are extracted from our PrimeKG build (`$CAGNN_ROOT/kg1`, 6.3 GB, not
in this repository) with the same filters the pooling uses: `drug_protein` edges whose
`display_relation` is **`target`** — that relation also carries enzymes, carriers and transporters, which
are excluded — and all `indication` edges. They are here so the join can be done without kg1. Node
indices are those of our build and match the `*_node` columns of the score files.

## What is *not* here

The labels. Positives are the proteins hit by drugs known to treat the disease, taken from ProtScape's
own release: `Protscape_release_final/data/downstream_tasks/therapeutic_target_dataset/` —
`therapeutic_target_summary.csv` and `splits/therapeutic_target_<disease>.npz` (15 diseases, `genes` and
`labels` arrays). That is the published ProtScape release, not ours to redistribute; `*.npz` is also
excluded by `.gitignore`. `pool_targets.py` reads it from `$CAGNN_BASE`.

## Reproducing our numbers

```bash
gunzip -k scores_A_1.csv.gz
python -I TxGNN/pool_targets.py --scores scores_A_1.csv     # needs kg1 and the ProtScape release
python -I TxGNN/pool_targets.py --baseline popularity
python -I TxGNN/pool_targets.py --baseline random
```

To pool only from these files instead, join `scores_*.csv` to `targets.csv` on `drug_node`, aggregate per
`gene_symbol` within each disease, and grade against the release's `genes`/`labels`. The `clean` column
drops every protein targeted by a drug that `indications.csv` links to that disease.

## Four things to keep in mind before comparing a new rule to ours

1. **Max-pooling inflates chance.** Random drug scores already reach **0.1474** AUPRC where prevalence is
   0.0753. A new rule has to be read against the no-model references *computed under that same rule*, not
   against our max-pooled 0.1508.
2. **Report `all` and `clean` both.** The positive class is defined by aggregating known drugs and TxGNN
   trained on those same indication edges, so naive pooling recovers the labels by construction.
   Circularity is worth **0.0382** of AUPRC on average over the ten arm × seed runs (0.0326 to 0.0451);
   on Parkinson, arm A seed 1, it is 0.646 → 0.402.
3. **Use all five seeds.** The standard deviation between seeds is **0.019**, larger than most pooling
   differences worth arguing about; C − A itself changes sign from one seed to the next.
4. **Average precision breaks ties at random** here (the paper's convention), and only arms A (Xavier,
   TxGNN as it ships) and C (the ProtScape mean injected) were scored.

Prevalence, references and per-seed values: [`../report.md`](../report.md) §1.5.
