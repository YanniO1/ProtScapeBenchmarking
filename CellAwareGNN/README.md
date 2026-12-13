# CellAwareGNN

**CellAwareGNN itself has not been run.** Its graph, scPrimeKG, is not distributed; we requested it from the authors on
13 December 2026. This folder therefore asks CellAwareGNN's question (does cell context help?) with ProtScape's vectors
and, inside a graph, on TxGNN.

## Where the work stands

| Part | State |
|---|---|
| Benchmark of the model | Not done. Only the published values are available: AUPRC 0.7990 (TxGNN, PrimeKG), 0.8156 (updated graph), 0.8264 (CellAwareGNN, scPrimeKG). |
| ProtScape on the model's kind of task | Cell-context tests at protein level (below). |
| The model on ProtScape's task | Not done. |
| ProtScape integrated in the model | Done by substitution, in TxGNN (below), not in CellAwareGNN. |

With scPrimeKG, the missing benchmark and a real integration would become possible.

## Does cell context help, at protein level? (15 diseases, kernel regression)

Code: `prot2.py` (the table), `prot.py` and `ctx.py` (choice of contexts per disease).

| Question | AUPRC difference [95 % CI over diseases] |
|---|---|
| Averaged ProtScape + sequence − sequence alone | +0.055 [+0.034 ; +0.080] |
| Averaged ProtScape + sequence − its shuffled copy | +0.091 [+0.070 ; +0.113] |
| Keeping each cell's own offset, against centring it | +0.000 |
| Attention network over contexts − kernel mean | −0.149 [−0.188 ; −0.114] |

## Inside the graph (TxGNN, five seeds)

The arm code is shared with `TxGNN/` and lives in `../common/` (`src/protscape_cagnn/runner/arms.py`,
`src/protscape_cagnn/injection/abmil.py`, `slurm/run_arm.sbatch`, `paired.py`).

| Contrast | AUPRC difference [95 % CI over seeds] | Reading |
|---|---|---|
| D − C: attention over contexts, against their mean | −0.0027 [−0.0082 ; +0.0027] | not established |
| D − E: the bags, against the same bags shuffled | +0.0088 [+0.0004 ; +0.0172] | thin |
| C − B: the mean, against its shuffled copy | +0.0050 [−0.0007 ; +0.0108] | not established |

Nothing establishes that ProtScape's gain comes from cell context. Design notes on the attention: `docs/`.
Setup: [`../README.md`](../README.md).
