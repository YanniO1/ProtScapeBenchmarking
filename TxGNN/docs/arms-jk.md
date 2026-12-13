# Bras J et K : ProtScape injecté ENTRE les deux couches (exploratoires)

Date : 2026-12-10. **Statut : exploratoires.** J et K ont été conçus **après** avoir vu les résultats des bras A à G
(`diagnostic-protscape.md`). Ils ne font pas partie du plan initial ; leurs résultats ne sont pas des comparaisons pré-enregistrées
sur le plan d'origine. La règle d'analyse ci-dessous est fixée **avant tout run** de J et K.

## Étape 0 : l'affirmation de départ est vérifiée (exécuté)

Affirmation : `HeteroRGCNLayer` n'a pas de connexion à soi-même, donc `inp[v]` n'atteint `h2(u)` que par une marche de longueur exactement 2.
Vérification sur graphe jouet avec les **vraies** couches `HeteroRGCNLayer` et le **vrai** `HeteroRGCN.forward(..., return_h=True)`
(`model.py:398` et `model.py:519`) : médicament D, gène cible g1 (`drug_protein` et `rev_drug_protein`), g1 et g2 reliés par `protein_protein` dans les deux sens, aucun autre chemin.

| Perturbation (+1 sur toutes les composantes) | Changement de l'embedding final de D | de g1 | de g2 |
|---|---|---|---|
| `inp[g1]` | **0,000** (strictement inchangé) | 0,952 | 0,000 |
| `inp[g2]` | **0,374** | 0,000 | 0,281 |

Écarts max en valeur absolue. L'affirmation est confirmée : l'`inp` du gène cible n'arrive pas dans l'embedding du médicament.
Rejoué en test (`test_h1.py`, `test_without_the_injection_inp_of_g1_never_reaches_D_the_claim_of_step_0`).
Lecture du code : `forward_minibatch` (`model.py:508`) a la même structure (couche 1 sur `blocks[0]`, couche 2 sur `blocks[1]`), donc la même propriété.

## Conception

- `inp` des gènes reste le Xavier de A (même graine). Rien d'autre ne change par rapport à A.
- Après `layer1` et `leaky_relu`, pour les nœuds `gene/protein` seulement : `h1_gene ← h1_gene + P(z_gene)`.
- `z` : la moyenne ProtScape à 100 dimensions du bras C (`mean.npy`), remise à l'échelle pour un **rms de 1** sur les 14 782 gènes couverts ; `z = 0` pour les 12 828 non couverts ; **gelé**.
- `P = Linear(100, 100, bias=False)`, **entraînable en pré-entraînement et en affinage** (10 000 paramètres ajoutés).
- **Échelle initiale de P**, calibrée **une fois** : `rms(P z) = rms(h1_gene)` sur les couverts à l'initialisation (`h1` = couche 1 de la graine courante, Xavier de A, graphe complet, CPU). Les deux valeurs sont journalisées (`[inject] P : rms(h1_gene) … | rms(P z) avant calibration …, apres …`).
- **J** : `z` réel. **K** (contrôle) : `z` permuté entre gènes couverts, avec **la permutation par graine du bras B** (test : `K.mean == B.mean`). Tout le reste est identique, y compris l'initialisation de P.
- Génération : ni `P` ni la calibration ne consomment le générateur global (générateur dédié, `fork_rng`) ; les poids partagés et le tirage suivant sont identiques dans A, J et K à graine égale.
- **Indices** : `35 + (graine − 1)·2 + (0 pour J, 1 pour K)`, soit 35 à 44 pour les graines 1 à 5. Les lettres H et I restent réservées à la voie « graphe ». Anciens indices inchangés.
- Mêmes conditions que les autres bras : `CAGNN_EXCLUDE_REV=1`, même fichier de test de la graine 1, 500 époques, mêmes journaux.

### Branchement (sans toucher à `txgnn/`)

Même principe que `attach.py` : `H1Injector` (`P` + tampon `z`) est un **sous-module de `model.model.layer2`**, et un `forward_pre_hook` de `layer2` lui passe `(graphe_ou_bloc, h_dict)`. `h_dict` est déjà `leaky_relu(h1)`.
- **Optimiseurs** : `P` est dans `model.parameters()`, donc dans l'AdamW du pré-entraînement et dans celui de `finetune`, construits chacun à leur début, après l'attache.
- **Plein graphe** : `h_dict['gene/protein']` est aligné sur les nœuds de `G` ; `z` en entier.
- **Mini-lots** : les lignes de `h_dict` sont les nœuds source du bloc 1 ; on prend `z[NID d'origine]` (`blocks[1].srcnodes['gene/protein'].data[dgl.NID]`), jamais la position locale.
- **`best_model`** : le hook lit `module.h1_inject` et ne referme rien ; la copie profonde utilise son propre `P`.
- **Sauvegarde** : `layer2.h1_inject.P.weight` et `layer2.h1_inject.z` sont dans `model.pt`.
- Le décodeur et le module de similarité des maladies ne sont pas touchés (aucun fichier de `txgnn/` modifié ; le hook ne s'applique qu'à `layer2`).
- `--disease_eval` est refusé pour J et K (`load_pretrained` strict ne relit pas `h1_inject`), comme pour D et E.

## Règle d'analyse (fixée avant tout run)

- **Contraste principal : J − K**, apparié par graine, sur **les 5 graines**, AUPRC micro de test.
- Un gain est dit **démontré** seulement si la **moyenne ≥ 0,005** ET si l'**intervalle de confiance à 95 % (t de Student, 4 degrés de liberté, `moyenne ± 2,776·écart-type/√5`) exclut 0**.
- **Secondaires** : J − A et K − A. K − A mesure l'effet d'ajouter P et du bruit sans biologie.
- On rapporte **les 5 graines quel que soit le résultat**. Pas d'arrêt anticipé, pas de réglage de l'échelle ni de P après coup.
- J et K sont étiquetés **exploratoires** dans tout rapport.

## Limites

- **Conçus après avoir vu A à G** : choix de la voie, de l'échelle (rms de `h1`) et du seuil 0,005 influencés par ces résultats ; toute lecture est exploratoire.
- **Un seul jeu de test** (graine 1) pour toutes les graines : la variance entre graines ne contient pas la variabilité du jeu de test.
- **n = 5 graines** : l'intervalle t à 4 degrés de liberté est large ; un vrai effet de l'ordre de 0,005 peut ne pas être « démontré ».
- **P ajoute 10 000 paramètres entraînables** (weight decay AdamW par défaut 0,01 appliqué aussi à P, même taux d'apprentissage que le reste) : J − K isole le contenu biologique, mais J − A mélange contenu et capacité ajoutée ; K − A mesure la part non biologique.
- Seuls les gènes **couverts** (14 782 sur 27 610) reçoivent de l'information ; un médicament ou une maladie sans voisin protéique couvert n'en reçoit pas (15 % des médicaments, 34 % des maladies de test n'ont aucun voisin protéique).
- La moyenne ProtScape garde la perte due à la projection aléatoire mesurée dans le diagnostic (AUROC « même voie » 0,737 contre 0,784 en PCA-100) ; non modifiée ici.
- Le journal `#param` du pré-entraînement passe de 1 015 000 à 1 025 000.

## Ce qui est testé, ce qui ne l'est pas

**Exécuté** (CPU, 135 tests au total passent) : étape 0 ; `tests/test_h1.py` (12 tests, vraies couches et vrai `forward` / `forward_minibatch` de `txgnn`, sur graphes jouets) :
1. perturber `z[g1]` change l'embedding final de D ;
2. avec `P = 0`, sortie identique au bras A ;
3. mini-lot à voisins complets = passage plein graphe (130 nœuds comparés, `NID ≠` position locale dans au moins un lot ; une variante par position locale est bien détectée) ;
4. même graine : poids partagés et tirage aléatoire suivant identiques dans A, J, K ;
5. K est une vraie permutation de J sur les couverts, non couverts à 0, même permutation que B ;
6. `P` a un gradient non nul dans les deux phases et figure dans les deux optimiseurs ; sauvegarde/rechargement conserve P et z ; la copie profonde garde son propre P ;
+ calibration (rms de P z = rms de h1 à 1e-5 près, `G` non pollué) ; ajout après `leaky_relu` et non avant.
Câblage de `inject_before_pretrain` pour J et K sur le **vrai** `kg1` et les **vraies** features, avec un faux graphe et de fausses couches (14 782 appariés, 12 828 lignes de `z` nulles, `inp` inchangé, somme de contrôle des non couverts = celle de A, P identiques entre J et K, z différents).

**Non exécuté** : le passage complet sur le vrai `HeteroRGCN` avec prédicteur ; le pré-entraînement avec `DataLoader` à 4 processus sur le vrai graphe ; le comportement sur GPU ; la valeur réelle de `rms(h1_gene)` (le 0,0607 vu dans le câblage vient d'un faux graphe) ; `scripts/smoke_jk.py` (écrit, jamais exécuté).

## Commandes (rien n'est soumis)

Essai de fumée (5 pas de pré-entraînement, 3 époques d'affinage, validation puis test, J puis K, graine 1 ; écrit seulement sous `$CAGNN_ROOT/smoke_jk/`, jamais dans `runs/` ni `logs/arm_*`) :

```bash
sbatch $CAGNN_ROOT/ProtScapeBenchmarking/common/slurm/smoke_jk.sbatch
```

À lire ensuite : `smoke_jk/report_J.json` et `report_K.json` (`completed`, `optimizer_pretrain_has_P`, `optimizer_finetune_has_P`, `P_grad_nonzero_pretrain` et `_finetune`, `P_changed_in_pretrain` et `_in_finetune`, `z_unchanged`, `inp_unchanged`, `best_model_has_its_own_P`, `saved_has_P_and_z`, `saved_equals_best_model`) et dans `log_J.txt` les deux lignes `[inject]` (rms de h1 et de P z).

Si l'essai passe, les 10 runs complets :

```bash
sbatch --array=35-44%4 $CAGNN_ROOT/ProtScapeBenchmarking/common/slurm/run_arm.sbatch
```

La ligne de commande remplace le `--array` du script (resté sur le plan A à D). Ordre seed-major : une graine complète (J, K) à chaque paire d'indices.

## Surcoût estimé (non mesuré)

- **Mémoire** : `z` = 27 610 × 100 flottants ≈ 11 Mo, `P` = 10 000 paramètres. Négligeable devant les 24 Go demandés.
- **Temps par pas** : une multiplication `(lignes × 100) × (100 × 100)` ; ≈ 0,3 GFLOP par passage plein graphe, bien moins par mini-lot ; face à la propagation sur ~14 M d'arêtes, surcoût estimé **< 1 %** (non mesuré).
- **Une fois** : la calibration fait un passage plein graphe de la couche 1 **en CPU** au démarrage : quelques secondes à une minute, mémoire CPU non mesurée (le job a 24 Go).
