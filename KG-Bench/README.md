# ProtScape benchmarking

Does ProtScape's context-specific protein representation improve downstream drug-discovery
prediction? Two independent tracks, both answered with the same conclusion: **no measurable
improvement over a plain sequence embedding, in either setting.**

ProtScape (Thomas, Fournier, Jung, Patani, Frossard, Luisier, Vincent-Cuaz,
[doi 10.64898/2026.09.08.750135](https://doi.org/10.64898/2026.09.08.750135)) is a shared
heterophily-aware GNN encoder pretrained with masked S2GAE over 207 human cell-context PPI
networks. It emits one embedding per *(protein, context)* pair. All work here uses the
authors' recommended model `s2gae_att_k1_fixed_do04_uni5e6` from
[Zenodo record 22645081](https://zenodo.org/records/22645081), whose embedding dimension is
**1536** (3 layers x 512, `jumping_knowledge: concat`) — not the 512 the default config
suggests.

Encoders are frozen everywhere. Nothing here retrains ProtScape.

| Track | Task | Verdict |
|---|---|---|
| [1. KG-Bench bridge](#track-1-kg-bench-bridge) | Drug-disease link prediction, time-split | No arm separates from the baseline; every 95% CI contains zero |
| [2. Disease-aware targets](#track-2-disease-aware-therapeutic-target-scoring) | One model scoring *(protein, disease)* over 15 diseases, including unseen ones | Parity with 15 per-disease models; ProtScape and ESM2 indistinguishable |

---

## Track 1: KG-Bench bridge

KG-Bench (Wei, Sasi, Piepenbrock, Huynen, 't Hoen + SIMPATHIC Consortium, *Bioinformatics*
2026, 42(5), code at [cmbi/Benchmark_GNN_OpenTargets](https://github.com/cmbi/Benchmark_GNN_OpenTargets))
predicts drug-disease edges on a time-split Open Targets knowledge graph: train on 2021.06
(996 edges), validate on edges added by 2023.06, test on 2024.06, across six GNN
architectures at a fixed recipe (3 layers, 16 hidden channels).

Its Target nodes carry almost nothing — a one-hot `bioType` and a node-type vector, feature
dimension 2, over just **726 Target nodes**. Replacing that with a protein representation is
the natural injection point, and the framework already fixes everything else, so any
difference is attributable to the features.

### Arms

Each arm changes only what sits on the 726 gene rows. Everything downstream is KG-Bench,
unmodified.

| Arm | Target node features | Code |
|---|---|---|
| `baseline` | KG-Bench's own features, unchanged | — |
| `esm2` | ESM2-3B layer 33, 2560-d + missing flag | [`bridge/build_esm2_graph.py`](bridge/build_esm2_graph.py) |
| `protscape` | Mean over the protein's context embeddings, 1536-d + missing flag | [`bridge/build_protscape_features.py`](bridge/build_protscape_features.py) |
| `armB` | Gated ABMIL over the protein's full bag of 207 context vectors, 16-d output, trained **jointly** with the GNN from the single drug-disease loss | [`bridge/armB.py`](bridge/armB.py) |
| `armD` | `armB` over the paper's cell-extended instances `[protein 1536 \|\| context cell embedding 1536]` | [`bridge/armD.py`](bridge/armD.py) |

`armB` and `armD` are the real test: ABMIL learns one weight per context from KG-Bench's own
loss, so no context is chosen by hand and no disease is referenced — the pooling stays valid
across all 9,336 diseases. Mapping is Ensembl gene ID -> uppercase HGNC symbol; uncovered
targets get a zero vector plus a missing flag ([`results/kgbench/target_feature_audit.csv`](results/kgbench/target_feature_audit.csv)).

Two arms were built but not carried into the final grid: **Arm A**, seven hand-picked
PD-relevant brain contexts concatenated and PCA-reduced
([`bridge/ARM_A_CONTEXTS.md`](bridge/ARM_A_CONTEXTS.md), fixed before any result was seen),
dropped because fixing brain contexts globally gives every protein brain features while the
model scores drugs for diabetes, asthma and cancers — a handicap, not a selection
experiment. And **Arm C**, ESM2 plus ABMIL, superseded by `armD`.

### Result

5 arms x 6 architectures x 5 seeds, tested at negative ratios 1:1, 1:10 and 1:100
(one trained model evaluated three ways). Full numbers in
[`results/kgbench/final_report.txt`](results/kgbench/final_report.txt).

AUC deltas against `baseline`, pooled over the six architectures, 95% test-pair bootstrap CI:

| Arm | 1:1 | 1:10 | 1:100 |
|---|---|---|---|
| `armB` | +0.013 [−0.005, +0.032] | +0.004 [−0.010, +0.019] | +0.005 [−0.008, +0.019] |
| `protscape` | +0.007 [−0.009, +0.024] | +0.004 [−0.010, +0.017] | +0.004 [−0.008, +0.017] |
| `armD` | +0.005 [−0.011, +0.023] | −0.003 [−0.016, +0.012] | −0.001 [−0.013, +0.013] |
| `esm2` | +0.004 [−0.011, +0.019] | +0.006 [−0.006, +0.018] | +0.008 [−0.004, +0.020] |

**Every interval contains zero.** Per-architecture deltas are larger but inconsistent in sign
across architectures and ratios, which is what seed noise on 996 training edges looks like.

The attention diagnostic says why: normalised entropy of the learned per-context weights is
**0.955–0.991** where 1.0 is uniform, with mean maximum weight 0.027–0.060 against a uniform
0.016 ([`results/kgbench/final_abmil_attention_summary.csv`](results/kgbench/final_abmil_attention_summary.csv)).
ABMIL had the capacity to weight contexts and essentially declined to.

This is consistent with KG-Bench's own ablations, which report that shuffling drug-disease
edges destroys all models while removing node features barely matters: **graph structure
carries this task.** With 996 training edges, 726 Target nodes and 72,977 disease-target
edges already in the graph, there is little room for protein features to add anything.

---

## Track 2: disease-aware therapeutic-target scoring

ProtScape's own Therapeutic Target evaluation is 15 separate per-disease protein
classifiers. This track replaces them with **one model that scores a *(protein, disease)*
pair**, so a single model covers all 15 diseases and can score a disease it never saw.

```
frozen per-(protein, context) embeddings
        |
        v  gated ABMIL over the protein's bag of contexts     (trained here, disease-agnostic)
      z_p
        |                e_d  = fixed disease vector
        v                      |
   MLP([ z_p ; W e_d ]) -> logit,  BCE
```

No per-disease learned parameters: the disease enters only through `e_d`, which is what makes
zero-shot scoring possible. The ABMIL and the MLP train simultaneously from the one loss.

### The gate: does the disease vector carry target information?

Run before any training, as a precondition ([`downstream_tasks/disease_aware/gate.py`](downstream_tasks/disease_aware/gate.py)).
Build a 15x15 cosine-similarity matrix for each candidate disease representation and a 15x15
Jaccard matrix of the diseases' positive target sets, then correlate them over the 105
off-diagonal pairs with a Mantel permutation test (10,000 permutations).

| Candidate | Spearman rho (p) |
|---|---|
| SapBERT text embedding of MONDO label + definition | +0.12 (0.071) |
| SapBERT, label only | +0.18 (0.012) |
| **ProtScape mean over Open Targets genetic-association genes** | **+0.50 (0.002)** |
| ProtScape genetic, own labelled proteins excluded | +0.48 (0.003) |
| *reference: Jaccard of the genetic gene sets alone* | *+0.45 (0.006)* |

The text route failed and was dropped. The genetic route passed and was used.
**Genetic evidence only, never ChEMBL or drug evidence** — that is where the labels come
from. The exclusion variant drops each disease's own labelled proteins from its gene set, so
the vector cannot encode the label rule; it barely moved the result, so the signal is not an
artefact of that leak.

Two honest caveats carried into the write-up: the gene-set overlap alone reaches +0.45 of the
+0.48, so most of the agreement is which genes, not ProtScape's representation of them; and
heart failure (5 genes) and NASH (3 genes) have gene sets too small to mean much, with NASH's
nearest neighbours biologically wrong.

### A leak in the release's folds, and the fix

The release assigns its 6 folds **independently per disease**. Concatenating the 15 tasks
therefore puts a protein in fold 0 (test) for one disease and in a training fold for another.
Measured: **278 of 308** leave-one-disease-out test positives are a positive for some
training disease, and only 64 of 2,104 proteins keep a consistent fold number. `CHRM3`, for
instance, is a training positive for six diseases while being a fold-0 test positive for
Parkinson's, COPD and CKD.

[`downstream_tasks/disease_aware/shared_folds.py`](downstream_tasks/disease_aware/shared_folds.py)
gives every protein **one fold used by all 15 diseases**, stratified by how many diseases it
is positive for and how many cohorts it belongs to, so a test protein is absent from training
everywhere. Verified `test_pos_also_pos_in_train_rows = 0` for every disease; fold sizes
351/351/351/351/350/350. It also writes a dataset directory with the label tables unchanged
and only the fold arrays replaced, which lets ProtScape's own trainer run on the identical
folds through its existing `--task-csv` — so the baseline comparison needs no change to
repo code.

**Both fold schemes are reported.** Everything below is the shared folds; the release-fold
numbers are kept in [`results/disease_aware/release_folds/`](results/disease_aware/release_folds/)
as the leaky arm, because the comparison between them is itself a finding.

### Result

3 seeds, each the mean over 5 fold models; macro over the 15 diseases. Per-disease tables in
[`results/disease_aware/shared_folds/results.md`](results/disease_aware/shared_folds/results.md).

| Arm | AUROC | AUPRC | (release folds) |
|---|---|---|---|
| Per-disease ABMIL, ProtScape's own 15 models | 0.865 | 0.570 | 0.883 / 0.632 |
| Disease-aware, seen diseases | 0.871 | 0.598 | 0.951 / 0.755 |
| ESM2 control, seen diseases | 0.846 | 0.570 | 0.953 / 0.825 |
| Disease-aware, unseen disease (LODO) | 0.808 | 0.376 | 0.907 / 0.547 |
| ESM2 control, unseen disease (LODO) | 0.757 | 0.309 | 0.897 / 0.513 |

**The formulation works.** One model with no per-disease parameters reaches 0.808 macro AUROC
on a disease held out of training entirely, with its test proteins absent from training under
every disease.

**It does not beat the per-disease models.** Paired over the 15 diseases, the AUPRC advantage
is +0.027 (9/15 wins, Wilcoxon p = 0.21) and the AUROC advantage +0.005 (p = 0.68). The
defensible claim is parity — one model matching fifteen separately tuned ones, which is worth
something, but is not an improvement.

**ProtScape and ESM2 are indistinguishable.** On shared folds ProtScape is nominally ahead
everywhere (seen AUPRC 0.598 vs 0.570, 9/15, p = 0.52; LODO 0.376 vs 0.309, p = 0.30), none
of it significant at n = 15. The per-disease spread runs from +0.35 (heart failure) to −0.26
(PAH), so there is no uniform effect — and heart failure, the largest single contributor, is
one of the two diseases the gate flagged as near-noise.

**The fold scheme reverses the ProtScape-vs-ESM2 ranking**, which is the methodological point
worth keeping. On the leaky folds ESM2 won decisively (0.825 vs 0.755 AUPRC, 3/15 wins,
p = 0.010); on clean folds the direction flips. When 90% of test positives are training
positives elsewhere, the task rewards recognising specific proteins, and a 2560-d sequence
embedding carries protein identity more directly than pooled context vectors. Remove that and
the ranking changes. Any benchmark on these 15 tasks that concatenates them needs to fix the
folds first.

Learned attention is clearly non-uniform here, unlike in track 1 — secretory cell 2.05,
intrahepatic cholangiocyte 2.03, mucus secreting cell 2.02 against 1.0 for uniform
([`results/disease_aware/shared_folds/context_attention.csv`](results/disease_aware/shared_folds/context_attention.csv)).
Given the ESM2 result, what it learned is not information that improves the prediction.

---

## Layout

```
configs/disease_aware.yaml            all paths, each overridable by a DA_<KEY> env var
downstream_tasks/disease_aware/       track 2 — an overlay on a ProtScape checkout
  settings.py                         config + env resolution, the 15 disease ids
  prep_external.py                    one-off download: Open Targets tables, SapBERT
  build_cache.py                      6.9 GB protein_embeddings.pt -> compact per-protein cache
  gate.py                             the step-2 precondition above
  disease_vectors.py                  the fixed e_d, identical gene sets for both arms
  shared_folds.py                     one fold per protein, shared by all 15 diseases
  model.py                            ABMILEncoder, VectorEncoder, PairScorer
  train.py                            seen / lodo, protscape / esm2, one JSON per run
  baseline.py                         ProtScape's own per-disease ABMIL, unchanged
  gather.py                           run JSONs -> results.md / results.csv
scripts/disease_aware/                SLURM batch scripts and submitters
bridge/                               track 1 — standalone scripts
results/                              every number reported above
```

Track 2 lives at the paths it occupies inside a ProtScape checkout, because the module
imports from the `downstream_tasks` package (`..data.partitions`, `..models.attention`). Copy
or symlink `configs/`, `downstream_tasks/disease_aware/` and `scripts/disease_aware/` into a
clone of [AI-for-RNA-Biology/ProtScape](https://github.com/AI-for-RNA-Biology/ProtScape).
**No existing repo file was modified by either track.**

## Reproducing

Prerequisites: the Zenodo release unpacked (~90 GB for archive plus contents), and a conda
environment with torch 2.4, PyG 2.6, transformers 4.46, scikit-learn.

```bash
# once: Open Targets 24.03 tables and SapBERT weights, cached for offline compute nodes
python -m downstream_tasks.disease_aware.prep_external

# track 2
python -m downstream_tasks.disease_aware.build_cache          # compact embedding cache
python -m downstream_tasks.disease_aware.disease_vectors      # the fixed e_d
python -m downstream_tasks.disease_aware.shared_folds         # the fold fix
bash scripts/disease_aware/submit_step2.sh                    # the gate
bash scripts/disease_aware/submit_shared.sh                   # the grid, shared folds
bash scripts/disease_aware/submit_step4.sh                    # the grid, release folds
python -m downstream_tasks.disease_aware.gather --tag shared
```

Every run writes its own JSON and is skipped if that JSON exists, so an interrupted array
resumes by resubmitting. All paths come from `configs/disease_aware.yaml` or `DA_*` env
vars; nothing is hardcoded. The SLURM scripts target an EPFL `l40s` partition, where the
`academic` QOS rejects CPU-only jobs and caps memory at 5,900 MB per CPU and 8 cores per GPU
— hence `--cpus-per-task=8 --mem=46G` throughout.

Track 1 scripts build their graphs from a KG-Bench checkout and expect it beside this one;
they take paths from `~/ML` and are the least portable part of the repository.

## Notes for anyone continuing this

- **The repo's `download_opentargets.sh` cannot work as written.** `ftp.ebi.ac.uk/robots.txt`
  is `Disallow: /`, so recursive `wget` fetches zero parquet parts while exiting successfully.
  `prep_external.py` uses Open Targets' documented rsync endpoint instead.
- **22 Parkinson's negatives carry `genetic_association` evidence** in Open Targets 24.03,
  though the stated label rule excludes targets with any non-literature association — among
  them ATP2A1, CD19, CEL, COL3A1, HLA-DRA, HLA-DRB5, HSD17B1, ITGAX. The release's own
  association export lists these as literature-only, so the shipped negatives appear not to
  have been filtered with the 24.03 data the README cites. Nothing here was changed on that
  basis; it is a question for the authors.
- **There is no Parkinson's context and no dopaminergic-neuron context** among the 207. Since
  PD's defining pathology is dopaminergic neuron loss in the substantia nigra, any PD-specific
  claim rests on support and surrounding cell types, with a midbrain-derived inhibitory neuron
  as the nearest stand-in. ALS-related states *are* present and are where ProtScape has its
  strongest home-turf advantage.
- Context attribution from ABMIL weights is a by-product of optimising the prediction loss,
  not a supervised per-context readout. Treat it as soft evidence.
- `bridge/probe_pd.py` is a positive control: whether a linear probe recovers the paper's PD
  labels from the embeddings *as extracted here*. Run it before trusting any negative result
  about the embeddings themselves.
