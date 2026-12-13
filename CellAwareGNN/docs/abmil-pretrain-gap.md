# Arm D (and E): what happens to the attention during pretraining

Note of 2026-12-09. §x references point to `00-contexte.md` (a working note that is not in this repository). **Nothing is
decided here**: the risk is described, the options are listed without a recommendation. None of this has run on the real `HeteroRGCN`:
the wiring is tested with a fake model that has the same call contract (`tests/test_attach.py`).

## What happens, in order

1. **Before pretraining.** `model_initialize` draws the Xavier vectors (run seed, identical to arm A).
   The new attention (100 dim, 53,248 parameters, `make_abmil`) is initialised **in an isolated generator**,
   without consuming the global random stream. Its output is computed **once, without gradient**, and written into
   `G.nodes['gene/protein'].data['inp']` for the 14,782 covered genes; the other 12,828 keep their Xavier vector.
2. **During pretraining** (2 epochs, 10,280 steps). TxGNN reads the features through
   `blocks[0].srcdata['inp']` in 4 child processes (`num_workers=4`): **no gradient reaches the
   attention** (§7.3). Its weights stay **exactly those of the random initialisation**, and the injected features are
   **constant** during the whole pretraining. The attention is not even attached to the model yet: the pretraining log
   is identical to that of arm A (`#param: 1015000`).
3. **At finetuning.** `attach_trainable_attention` adds the attention as a submodule of `model.model`
   (hence into the AdamW of `TxGNN.finetune`, without touching `TxGNN.py`), and a pre-hook recomputes `inp` before every
   full pass, with gradient. On the **first** pass, the features are those of pretraining
   (same weights, same inputs); then the attention trains on the drug-disease loss (lr 5e-4,
   shared ReduceLROnPlateau) and the features **change at every epoch**.

## The risk: a gap between pretraining and finetuning

The GNN is pretrained on features `F0`, produced by a **random** attention; it is then finetuned on features `F_t`
that move away from `F0` as the attention learns. Yet pretraining is worth +0.0745 AUPRC (§3.4): it is the heaviest
factor we have measured. If `F_t` moves far from `F0`, the pretrained weights could serve less well than in arm C,
where the features are identical from start to end.

- **What is not measured**: the size of the gap `‖F_t − F0‖ / ‖F0‖`. It depends on how fast the attention moves away
  from initialisation, which I do not know. I also do not know whether `F0` is close to the plain mean (hence to C):
  my measurements on the random ABMIL (see `abmil-options.md`) use Gaussian instances, not the real projected
  ProtScape instances.
- **Consequence for interpretation**: the D − C contrast mixes (i) attention against mean, (ii) the fact that the
  attention is trained only at finetuning and (iii) the gap above. Arm E (same mechanisms on shuffled bags) bounds
  all of these attention effects **without biological content**; the D − E comparison is the one that isolates content.

## Options (not decided)

| Option | Effect | Cost |
|---|---|---|
| Keep as is | D = attention trained at finetuning only. | None, but the gap stays unquantified. |
| Measure the gap | Log `‖F_t − F0‖ / ‖F0‖` at each validation: quantifies the risk before interpreting D. | A few lines in `BagInjector`; not done. |
| Freeze the attention at finetuning | No gap, but D ≈ C if the random attention is close to uniform (option (a) of `abmil-options.md`). | Loses the adaptation to the task. |
| Also train during pretraining | Removes the gap. | Impossible without modifying `TxGNN.py`: features are read there in child processes without gradient. |

## Other limitations of arms D and E

- **Per-disease evaluation not supported** (`--disease_eval` refused for D/E). `load_pretrained` creates a new model and
  then loads `model.pt` in strict mode: the `injector.abmil.*` keys are extra there, and `inp` is read back from
  `node_embs.pt`. Arms A to C do not have this problem, and the `reimport` run had already disabled it.
- **Copy of the best model.** `finetune` keeps `best_model = copy.deepcopy(self.model)` and evaluates the test on it.
  The pre-hook is a module-level function (no closure) so that the copy uses **its own** attention, that of the best
  validation. A dedicated test covers this, and it does fail with a naive closure.
- **GPU memory, not measured.** The attention goes through all instances at every full pass, including every
  validation (`evaluate_fb` is not under `no_grad`). Rough estimate, for ≈ 1.12 M instances if the file is float32:
  a few `(N, 256)` tensors ≈ 1.15 GB each, plus one `(N, 8, 100)` tensor ≈ 3.6 GB in `abmil.py`, so of the order of
  10 GB with autograd. The heads differ only in their weights (the values are the instances): averaging the 8 attention
  weights before the sum is mathematically equivalent and removes the `(N, 8, 100)` tensor. That would modify `abmil.py`,
  which was to be left untouched, so it was not done.
- **Weight decay.** The AdamW of `finetune` applies its default weight decay (0.01) to the attention too.
- **Time.** Not measured: hence `--time=03:00:00` in `slurm/run_arm.sbatch` instead of 02:30.
