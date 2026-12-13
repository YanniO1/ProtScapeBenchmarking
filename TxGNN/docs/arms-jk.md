# Arms J and K: ProtScape injected BETWEEN the two layers (exploratory)

Date: 2026-12-10. **Status: exploratory.** J and K were designed **after** seeing the results of arms A to G
(`diagnostic-protscape.md`). They are not part of the initial plan; their results are not pre-registered comparisons of the
original plan. The analysis rule below is fixed **before any run** of J and K.

## Step 0: the starting claim is checked (run)

Claim: `HeteroRGCNLayer` has no self-connection, so `inp[v]` reaches `h2(u)` only through a walk of length exactly 2.
Check on a toy graph with the **real** `HeteroRGCNLayer` layers and the **real** `HeteroRGCN.forward(..., return_h=True)`
(`model.py:398` and `model.py:519`): drug D, target gene g1 (`drug_protein` and `rev_drug_protein`), g1 and g2 linked by
`protein_protein` in both directions, no other path.

| Perturbation (+1 on all components) | Change of the final embedding of D | of g1 | of g2 |
|---|---|---|---|
| `inp[g1]` | **0.000** (strictly unchanged) | 0.952 | 0.000 |
| `inp[g2]` | **0.374** | 0.000 | 0.281 |

Maximum absolute differences. The claim is confirmed: the `inp` of the target gene does not reach the drug's embedding.
Replayed as a test (`test_h1.py`, `test_without_the_injection_inp_of_g1_never_reaches_D_the_claim_of_step_0`).
Code reading: `forward_minibatch` (`model.py:508`) has the same structure (layer 1 on `blocks[0]`, layer 2 on `blocks[1]`), hence the same property.

## Design

- The genes' `inp` stays the Xavier of A (same seed). Nothing else changes compared to A.
- After `layer1` and `leaky_relu`, for `gene/protein` nodes only: `h1_gene ← h1_gene + P(z_gene)`.
- `z`: the 100-dim ProtScape mean of arm C (`mean.npy`), rescaled to an **rms of 1** over the 14,782 covered genes;
  `z = 0` for the 12,828 uncovered genes; **frozen**.
- `P = Linear(100, 100, bias=False)`, **trainable during pretraining and finetuning** (10,000 parameters added).
- **Initial scale of P**, calibrated **once**: `rms(P z) = rms(h1_gene)` on the covered genes at initialisation (`h1` = layer 1 of the current seed, Xavier of A, full graph, CPU). Both values are logged (`[inject] P: rms(h1_gene) … | rms(P z) before calibration …, after …`).
- **J**: real `z`. **K** (control): `z` permuted between covered genes, with the **same permutation as arm B's seed** (test: `K.mean == B.mean`). Everything else is identical, including P's initialisation.
- Generation: neither `P` nor the calibration consumes the global generator (dedicated generator, `fork_rng`); the shared weights and the next draw are identical in A, J and K at equal seed.
- **Indices**: `35 + (seed − 1)·2 + (0 for J, 1 for K)`, i.e. 35 to 44 for seeds 1 to 5. Letters H and I stay reserved for the "graph" route. Older indices are unchanged.
- Same conditions as the other arms: `CAGNN_EXCLUDE_REV=1`, the same seed-1 test file, 500 epochs, the same logs.

### Wiring (without touching `txgnn/`)

Same principle as `attach.py`: `H1Injector` (`P` + buffer `z`) is a **submodule of `model.model.layer2`**, and a `forward_pre_hook` of `layer2` passes it `(graph_or_block, h_dict)`. `h_dict` is already `leaky_relu(h1)`.
- **Optimizers**: `P` is in `model.parameters()`, hence in the pretraining AdamW and in `finetune`'s, each built at its own start, after attaching.
- **Full graph**: `h_dict['gene/protein']` is aligned on the nodes of `G`; `z` in full.
- **Minibatches**: the rows of `h_dict` are the source nodes of block 1; `z[original NID]` is taken (`blocks[1].srcnodes['gene/protein'].data[dgl.NID]`), never the local position.
- **`best_model`**: the hook reads `module.h1_inject` and closes over nothing; the deep copy uses its own `P`.
- **Saving**: `layer2.h1_inject.P.weight` and `layer2.h1_inject.z` are in `model.pt`.
- The decoder and the disease similarity module are not touched (no file of `txgnn/` modified; the hook only applies to `layer2`).
- `--disease_eval` is refused for J and K (strict `load_pretrained` does not read back `h1_inject`), as for D and E.

## Analysis rule (fixed before any run)

- **Main contrast: J − K**, paired by seed, over **the 5 seeds**, test micro AUPRC.
- A gain is said to be **demonstrated** only if the **mean ≥ 0.005** AND the **95 % confidence interval (Student t, 4 degrees of freedom, `mean ± 2.776·std/√5`) excludes 0**.
- **Secondary**: J − A and K − A. K − A measures the effect of adding P and noise without biology.
- **All 5 seeds are reported whatever the result.** No early stopping, no tuning of the scale or of P after the fact.
- J and K are labelled **exploratory** in any report.

## Limitations

- **Designed after seeing A to G**: the choice of route, of scale (rms of `h1`) and of the 0.005 threshold are influenced by those results; any reading is exploratory.
- **A single test set** (seed 1) for all seeds: the between-seed variance does not include test-set variability.
- **n = 5 seeds**: the t interval at 4 degrees of freedom is wide; a true effect of order 0.005 may not be "demonstrated".
- **P adds 10,000 trainable parameters** (AdamW's default weight decay 0.01 also applies to P, same learning rate as the rest): J − K isolates the biological content, but J − A mixes content and added capacity; K − A measures the non-biological part.
- Only the **covered** genes (14,782 out of 27,610) receive information; a drug or disease with no covered protein neighbour receives none (15 % of drugs, 34 % of test diseases have no protein neighbour at all).
- The ProtScape mean keeps the loss due to the random projection measured in the diagnostic (AUROC "same pathway" 0.737 against 0.784 with PCA-100); not changed here.
- The pretraining `#param` log goes from 1,015,000 to 1,025,000.

## What is tested, what is not

**Run** (CPU, 135 tests pass in total): step 0; `tests/test_h1.py` (12 tests, real layers and real `forward` / `forward_minibatch` of `txgnn`, on toy graphs):
1. perturbing `z[g1]` changes D's final embedding;
2. with `P = 0`, the output is identical to arm A's;
3. a minibatch with full neighbourhood = a full-graph pass (130 nodes compared, `NID ≠` local position in at least one batch; a variant by local position is indeed detected);
4. at equal seed: shared weights and next random draw identical in A, J, K;
5. K is a true permutation of J on the covered genes, 0 on the uncovered ones, same permutation as B;
6. `P` has a non-zero gradient in both phases and appears in both optimizers; saving/reloading keeps P and z; the deep copy keeps its own P;
+ calibration (rms of P z = rms of h1 to within 1e-5, `G` left unpolluted); addition after `leaky_relu` and not before.
Wiring of `inject_before_pretrain` for J and K on the **real** `kg1` and the **real** features, with a fake graph and fake layers (14,782 matched, 12,828 zero rows of `z`, `inp` unchanged, uncovered checksum = A's, P identical between J and K, z different).

**Not run**: the full pass on the real `HeteroRGCN` with the predictor; pretraining with the real graph's 4-process `DataLoader`; behaviour on GPU; the real value of `rms(h1_gene)` (the 0.0607 seen in the wiring check comes from a fake graph); `scripts/smoke_jk.py` (written, never run).

## Commands (nothing is submitted)

Smoke test (5 pretraining steps, 3 finetuning epochs, validation then test, J then K, seed 1; written only under `$CAGNN_ROOT/smoke_jk/`, never into `runs/` or `logs/arm_*`):

```bash
sbatch $CAGNN_ROOT/ProtScapeBenchmarking/common/slurm/smoke_jk.sbatch
```

To read afterwards: `smoke_jk/report_J.json` and `report_K.json` (`completed`, `optimizer_pretrain_has_P`, `optimizer_finetune_has_P`, `P_grad_nonzero_pretrain` and `_finetune`, `P_changed_in_pretrain` and `_in_finetune`, `z_unchanged`, `inp_unchanged`, `best_model_has_its_own_P`, `saved_has_P_and_z`, `saved_equals_best_model`) and in `log_J.txt` the two `[inject]` lines (rms of h1 and of P z).

If the smoke test passes, the 10 full runs:

```bash
sbatch --array=35-44%4 $CAGNN_ROOT/ProtScapeBenchmarking/common/slurm/run_arm.sbatch
```

The command line replaces the `--array` of the script (kept at the A to D plan). Seed-major order: a full seed (J, K) at each pair of indices.

## Estimated overhead (not measured)

- **Memory**: `z` = 27,610 × 100 floats ≈ 11 MB, `P` = 10,000 parameters. Negligible against the 24 GB requested.
- **Time per step**: one `(rows × 100) × (100 × 100)` multiplication; ≈ 0.3 GFLOP per full-graph pass, much less per minibatch; against propagation over ~14 M edges, estimated overhead **< 1 %** (not measured).
- **Once**: the calibration does one full-graph pass of layer 1 **on CPU** at startup: a few seconds to a minute, CPU memory not measured (the job has 24 GB).
