# ABMIL for arms D and E: two options (not decided)

Working note of 2026-12-09. The figures from `00-contexte.md` (a working note that is not in this repository) are carried over as is (§2.3, §7, §8).
What comes from inspecting the release's files is marked **[measured]**; the rest is an
inference or a calculation, and says so. **No option is chosen here.**

## The two options

| | (a) ABMIL at 100 dimensions | (b) The release's attention, 1,536 dimensions, frozen |
|---|---|---|
| Principle | Attention after the random projection 1536 → 100 (§7.2), on 100-dim instances. | Attention weights computed on each gene's 1,536-dim vectors; weighted bag average; then the same 1536 → 100 projection as for B and C. |
| Parameters added to TxGNN | **53,248** (+5.2 % on 1,015,000, §2.3) | **0**: the attention is computed offline. |
| Arm D | ABMIL with random, **frozen** weights, at 100 dim. | Precomputed, static feature table, like C. No gradient, no extra GPU memory. |
| Arm E | ABMIL **trained** at finetuning: the gradient of the drug-disease loss reaches the attention (§7.3, §7.4). | **Not defined as is**: with no added parameter, there is nothing to train, so E = D. See below. |

### Arm D under option (a): close to C

An ABMIL with random, frozen weights produces small attention logits, hence a softmax close to
uniform, hence a weighted average close to the plain mean: **D would be nearly identical to C**, and the
D − C contrast ("attention against the mean", §8) would measure almost nothing.

Indicative measurement **[measured, my `abmil.py`, default PyTorch weights, one bag of 70 Gaussian
instances]**: largest attention weight relative to the uniform 1/70 = 1.003 if the instances have
a standard deviation of 0.0085 (the targeted Xavier scale), 1.04 at 0.1, 1.38 at 1.0. The relative gap between the
output and the plain mean is 0.001, 0.007 and 0.057. The result therefore depends on the scale of the
instances fed into ABMIL; **the actual scale of the projected ProtScape instances has not been measured**
(`build_features.py` has not been run).

### Arm E under option (b)

Two paths, which will need distinguishing in the report:

1. **E = D** (frozen attention, nothing to train): arm E drops out of the plan, 4 arms remain.
2. **Unfreeze the attention**: the attention then has to be recomputed at every iteration on the
   1,536-dim bags (§7.4, point 2), hence kept in memory. Order of magnitude **[calculation, not checked]**:
   the embeddings file weighs 6,887,610,577 bytes, i.e. about 1.12 M vectors of 1,536 dim if the
   storage is float32 (dtype not checked), so on the order of 6.9 GB. Trained parameters:
   789,000 for a head of the same shape at 1,536 dim (2×(1536×256+256) + 256×8+8; calculation), i.e. +78 %
   on 1,015,000, against +5.2 % in (a). The gradient reaches the attention only at finetuning (§7.3).

## What the `fold_*.pt` files show (read-only inspection, `weights_only=True`, CPU)

This changes the reading of option (b) as formulated above:

- **[measured]** The release's attention takes **3,072** dimensions as input
  (`attention.v_layer.weight`: 256 × 3,072), not 1,536. It therefore does not apply as is to a
  1,536-dim gene vector. 3,072 = 2 × 1,536; `cell_embeddings.pt` is (207, 1,536). It is
  **plausible** that the input is a gene + context concatenation, but the files do not say so.
- **[measured]** A file does not hold only an ABMIL: attention 1,575,432 parameters, contextual
  projection `ctx_proj` 18,880,512 (two layers of 3,072 × 3,072), normalisation and a linear classifier
  81,409; total 20,537,353. The `norm`/`classifier` layer has an input of 27,136 = 8 × 3,072 + 2,560,
  where 2,560 is the ESM2-3B dimension (the release contains `gene_protein_embeddings_esm2_3B_layer33.plk`).
- **[measured]** Only one set of models is distributed: **Parkinson's (MONDO_0005180)**, 5 folds. Not 15.
  The name indicates an ABMIL with **8 heads, att256, progressive PDL dropout (pmax 0.5), ESM2
  fusion** ("ABMIL-PDL Contextual + ESM2" in `selected_configuration.csv`). The attention is therefore specific to
  one disease and trained on its labels.
- **[measured]** The weights are close to their default PyTorch initialisation: standard deviation 0.01047
  against the 0.01042 expected, cosine between folds ≈ 0, only 1 to 2 % of the weights outside the
  initialisation range, `norm.weight` ∈ [0.996, 1.007]. I draw no conclusion on what this implies for the
  quality of the learned attention; it means it too could be close to uniform,
  **which has not been measured on real instances**.

## To be decided

- If (b) must use the release's attention, it must be decided what to put in the 3,072 inputs, and
  which fold (the 5 folds are independent); otherwise (b) means "train a new attention at
  1,536 dim", which is no longer "the release's attention".
- The training labels of these weights are "Parkinson's therapeutic target protein": see
  the inspection report for what is (and is not) documented about the overlap with our test
  drug-disease edges. No conclusion is drawn here.
