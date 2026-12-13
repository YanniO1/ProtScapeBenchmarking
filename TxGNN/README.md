# TxGNN

| Question | Result | Code |
|---|---|---|
| Can TxGNN be reproduced? | AUPRC 0.7978 (five seeds) against 0.7990 published | `slurm/reimport.sbatch`, `legacy/cluster/` |
| ProtScape on TxGNN's task (258 diseases) | ProtScape + ESM-2 beats its shuffled copy by +0.0207 [+0.0100 ; +0.0313] and ESM-2 alone by +0.0132 [+0.0034 ; +0.0229] | `drug4.py`, `cmp4.py`, `drug2.py` |
| TxGNN on ProtScape's task | 0.151 ± 0.019 ("clean"), against 0.128 by chance and 0.119 for popularity | `scripts/score_pairs.py`, `pool_targets.py` |
| ProtScape injected into TxGNN (1,165 diseases) | mean vector against Xavier +0.0084 [+0.0013 ; +0.0155]; bags against shuffled bags +0.0088 [+0.0004 ; +0.0172] | in `../common/` (`slurm/run_arm.sbatch`, `scripts/eval_paper_metric.py`, `paired.py`) |

Other files: `scripts/per_disease_*.py` (per-disease ABMIL, exploratory), `slurm/{exclrev,frac05,nopre,run_timing}.sbatch`
(diagnostic runs of the baseline), `docs/`, `legacy/` (scripts from before the refactoring, kept as a record).

The `src/...` paths cited in the notes under `docs/` are in `../common/`. Setup: [`../README.md`](../README.md).
