# TxGNN

Partie 1 du rapport ([`../common/docs/rapport/`](../common/docs/rapport/)). Les chiffres ci-dessous en sont tirés.

| Section | Question | Résultat | Code |
|---|---|---|---|
| 1.1 | Reproduire TxGNN | AUPRC 0,7978 (cinq graines) contre 0,7990 publié | `slurm/reimport.sbatch`, `legacy/cluster/` |
| 1.2 | ProtScape sur la tâche de TxGNN (258 maladies) | ProtScape + ESM-2 bat sa copie permutée de +0,0207 [+0,0100 ; +0,0313] et ESM-2 seul de +0,0132 [+0,0034 ; +0,0229] | `drug4.py`, `cmp4.py`, `drug2.py` |
| 1.3 | TxGNN sur la tâche de ProtScape | 0,151 ± 0,019 (« propre »), contre 0,128 au hasard et 0,119 pour la popularité | `scripts/score_pairs.py`, `pool_targets.py` |
| 1.4 | ProtScape injecté dans TxGNN (1 165 maladies) | moyenné contre Xavier +0,0084 [+0,0013 ; +0,0155] ; sacs contre sacs permutés +0,0088 [+0,0004 ; +0,0172] | dans `../common/` (`slurm/run_arm.sbatch`, `scripts/eval_paper_metric.py`, `paired.py`) |

Autres fichiers : `scripts/per_disease_*.py` (ABMIL par maladie, exploratoire), `slurm/{exclrev,frac05,nopre,run_timing}.sbatch`
(runs de diagnostic de la référence), `docs/`, `legacy/` (scripts d'avant le refactoring, conservés comme trace).

Les chemins `src/...` cités dans les notes de `docs/` sont sous `../common/`. Mise en place : [`../README.md`](../README.md).
