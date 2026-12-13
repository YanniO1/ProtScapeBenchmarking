# protscape-cagnn

Injecter les vecteurs de protéines de **ProtScape** (207 contextes cellulaires, 14 782 gènes, 1 536 dimensions) dans
**TxGNN** (via le dépôt de CellAwareGNN, PrimeKG) pour la prédiction médicament–maladie, et mesurer ce que cela apporte.
Projet CS-433 (EPFL), calculs sur SCITAS Kuma. Le rapport qui présente les résultats est dans `docs/rapport/`.

Deux voies, qui ne se comparent pas entre elles (examens différents) :

| Voie | Ce qu'elle fait | Code |
|---|---|---|
| **Graphe** | écrase les vecteurs aléatoires des nœuds `gene/protein` de TxGNN, ré-entraînement complet, métrique de l'article de CellAwareGNN, 1 165 maladies, 5 graines | `src/protscape_cagnn/`, `scripts/eval_paper_metric.py`, `paired.py` |
| **Légère** | un petit ABMIL ou une régression à noyau par maladie sur les vecteurs gelés, sans graphe | `src/protscape_cagnn/perdisease/`, `drug2.py`, `drug4.py`, `prot2.py`, `cmp4.py` |
| **Partie (A)** | scores de TxGNN regroupés au niveau protéine (tâche de ProtScape) | `scripts/score_pairs.py`, `pool_targets.py` |

## Installation et chemins

Environnement conda `protscape` (python 3.10, torch, dgl, scikit-learn, pandas, matplotlib). Aucun chemin n'est écrit en dur :

- `CAGNN_ROOT` : dossier de travail qui contient ce dépôt et les données (`kg1/`, `features/`, `runs/`, `logs/`, `CellAwareGNN/`…).
  Par défaut : le dossier parent de ce dépôt.
- `CAGNN_BASE` : dossier qui contient `primekg/` et la release de ProtScape (`Protscape_release_final/`). Par défaut : le parent de `CAGNN_ROOT`.
- Les scripts `sbatch` écrivent leurs logs dans `logs/` **relativement au dossier de soumission** : soumettre depuis `CAGNN_ROOT`
  (`cd $CAGNN_ROOT && sbatch protscape-cagnn/slurm/<script>.sbatch`). Soumettre depuis un shell où l'environnement `protscape`
  n'est pas actif (`conda deactivate`), sinon le job échoue en quelques secondes.

Les données et modèles (`kg1/`, `features/`, `runs/`, `*.pt`…) ne sont pas dans le dépôt (voir `.gitignore`).

## Ordre d'exécution

```bash
# 0. CellAwareGNN : cloner le dépôt amont dans $CAGNN_ROOT/CellAwareGNN, puis appliquer le correctif obligatoire
#    (exclusion des arêtes inverses ; train.py refuse de tourner sans CAGNN_EXCLUDE_REV=1)
cd $CAGNN_ROOT/CellAwareGNN && git apply ../protscape-cagnn/patches/txgnn-exclude-rev.patch
cp ../protscape-cagnn/legacy/cluster/{export_testset,audit_overlap,train_pkg_reimport,train_pkg_nopre}.py scripts/

cd $CAGNN_ROOT
# 1. Référence TxGNN : export du jeu de test puis ré-import (bras A, graine 1)
sbatch protscape-cagnn/slurm/reimport.sbatch
# 2. Vecteurs de ProtScape -> features par gène (job sans entraînement)
sbatch protscape-cagnn/slurm/features.sbatch
# 3. Bras du graphe : un run = une tâche du tableau, ~1 h 14 de GPU (indices : en-tête de slurm/run_arm.sbatch)
#    tâche = (graine-1)*5 + {A:0,B:1,C:2,D:3,E:4} ; F,G : 25–34 ; J,K : 35–44
sbatch --array=1-3,5-8,10-13%4 protscape-cagnn/slurm/run_arm.sbatch
# 4. Notation avec la métrique de l'article (une tâche par graine), puis contrastes appariés
sbatch --array=1-5 protscape-cagnn/slurm/eval_paper_metric.sbatch
python -I protscape-cagnn/paired.py          # -> diagnostic/paper_metric/{summary.csv,paired_intervals.txt}
# 5. Voie légère, niveau médicament (258 maladies)
sbatch protscape-cagnn/slurm/drug4_fix.sbatch     # puis : python -I protscape-cagnn/cmp4.py --out why/drug4
python -I protscape-cagnn/drug2.py; python -I protscape-cagnn/prot2.py   # régression à noyau (39 et 15 maladies)
# 6. Partie (A) : TxGNN regroupé au niveau protéine (bras A et C, graines 1–5)
sbatch --export=ALL,ARM=A,SEED=1 protscape-cagnn/slurm/score_pairs.sbatch
python -I protscape-cagnn/pool_targets.py --scores $CAGNN_ROOT/why/pool/scores_A_1.csv
```

Les graines varient l'entraînement, la validation, les négatifs et l'initialisation ; **le jeu de test est le même pour les cinq
graines** (export de la graine 1). Les intervalles « sur les graines » sont ceux d'une t de Student sur les cinq écarts par graine.

## Tests

Tests unitaires (CPU, données synthétiques, plus les vraies couches de TxGNN pour `test_h1.py`) :

```bash
cd $CAGNN_ROOT && sbatch protscape-cagnn/slurm/tests.sbatch      # ~ quelques minutes ; log dans logs/tests_<job>.log
# ou, pour un seul fichier :  CUDA_VISIBLE_DEVICES= python -I -m unittest tests.test_arms   (depuis le dépôt)
```

## Contenu

| Dossier | Contenu |
|---|---|
| `src/protscape_cagnn/` | `features/` (sacs, projection, permutation), `injection/` (appariement, injection, ABMIL, bras J/K), `runner/` (bras A–K, entraînement), `eval/` (métrique de l'article, parseur de logs), `perdisease/` (ABMIL par maladie) |
| `scripts/` | notation (`eval_paper_metric.py`), partie (A) (`score_pairs.py`), essais de fumée, diagnostics `diagnostic/t1…t6` |
| `slurm/` | un script `sbatch` par étape ci-dessus |
| `patches/` | `txgnn-exclude-rev.patch` : correctif obligatoire du dépôt amont |
| `legacy/` | scripts d'avant le refactoring (`cluster/` : export/réimport du test, audit ; `local/` : couverture, baselines), conservés comme trace |
| `results/` | `runs.csv` et les logs des runs de diagnostic (chemins tels qu'enregistrés à l'époque) |
| `docs/` | notes de conception et de mesure (métrique, bras J/K, ABMIL par maladie, limites connues) et `docs/rapport/` |
