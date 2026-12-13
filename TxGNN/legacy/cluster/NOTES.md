# Run chronométré de CellAwareGNN — ce qu'il faut savoir avant de lancer

Objectif : **mesurer** le coût des deux phases d'entraînement, pas obtenir un
résultat. C'est le chiffre qui décide si l'injection des embeddings ProtScape
dans les features de nœuds est faisable, et c'est lui qui décide de la suite.

## Trois constats tirés du dépôt, qui déterminent la forme du run

**1. On mesure `train_pkg.py`, pas `train_pkg_u.py`.**
`train_pkg_u.py` exige `--test_set_path_format`, un fichier `test_edges_nodeid.csv`
« exporté du run PKG ». Or `export_test_set_by_nodeid` est **défini dans
`utils.py:558` et appelé nulle part** — ni par `create_split`, ni par les scripts.
PKG-U n'est donc pas exécutable en l'état. `train_pkg.py`, lui, est autonome.

**2. Les données de PrimeKG se téléchargent toutes seules.**
`TxData.__init__` récupère `kg.csv`, `node.csv` et `edges.csv` depuis Harvard
Dataverse, et conserve les fichiers déjà présents. Le `kg.csv` de `$CAGNN_BASE/primekg/`
est le même (datafile 7144484) : le copier évite un téléchargement.

**3. Le graphe « mis à jour » de PKG-U n'est pas publié.**
`TxData.__init__` télécharge inconditionnellement le PrimeKG d'origine. Pointer
`--data_path` sur un dossier vide pour PKG-U y installerait donc le graphe
d'origine, pas le graphe mis à jour. Celui-ci doit être fourni comme un `kg.csv`
déjà en place — et il n'est nulle part dans le dépôt.

## Pourquoi deux étapes

`prepare_split` construit `kg_directed.csv` puis le découpage, deux opérations
que le code annonce comme « takes several minutes », **sur CPU**. Les faire dans
le job GPU reviendrait à payer du L40S pour du prétraitement et à polluer la
mesure. `prep_cpu.py` les fait d'abord et les met en cache ; le job GPU affichera
alors `Splits detected... Loading splits....` et enchaînera sur le
pré-entraînement.

`prep_cpu.py` appelle de surcroît `export_test_set_by_nodeid`, ce qui comble le
manque du point 1 et rend un run PKG-U possible plus tard.

## Ordre des opérations

```
# 1. dépôt et dossiers
mkdir -p $CAGNN_ROOT/{kg1,runs,logs}
git clone https://github.com/OHPENLab/CellAwareGNN $CAGNN_ROOT/CellAwareGNN
cp $CAGNN_BASE/primekg/kg.csv $CAGNN_ROOT/kg1/

# 2. environnement — l'env conda `protscape` suffit (verifie le 2026-12-08 :
#    torch 2.4.0, dgl 2.4.0+cu124, CUDA 12.4 sur L40S). Une seule dependance
#    manque, et sans ses propres dependances pour ne rien faire remonter :
pip install --no-deps goatools

# 3. préparation CPU (noeud de connexion ou job CPU court)
python -I prep_cpu.py --repo $CAGNN_ROOT/CellAwareGNN \
                      --data_path $CAGNN_ROOT/kg1 --seed 1

# 4. run chronométré
sbatch run_timing.sbatch
```

## Ce qu'il faudra lire dans le log

Trois intervalles, à relever sur les horodatages :

| De | À | Ce que ça mesure |
|---|---|---|
| `Creating DGL graph....` | `Starting pretraining...` | construction du graphe DGL **et** la matrice de similarite entre maladies |
| `Starting pretraining...` | `Starting finetuning...` | **2 époques de pré-entraînement — le poste supposé dominant** |
| `Starting finetuning...` | `Evaluating on test set...` | 500 époques d'affinage en graphe complet |

Un cout n'etait pas prevu dans le Tableau 11 du rapport : `model_initialize`
construit `sim_all_etypes`, une similarite cosinus entre **toutes** les maladies
a partir de vecteurs indicateurs binaires de voisinage — matrice carree sur
~17 000 maladies, profils de plusieurs dizaines de milliers de dimensions. C'est
le deuxieme intervalle du tableau ci-dessus. S'il y a un depassement memoire,
c'est la, et 32 G n'y suffiront peut-être pas.

L'inconnue réelle cote calcul est la troisieme : l'échantillonneur à voisinage complet sur
deux sauts peut faire enfler le sous-graphe autour des nœuds de très haut degré.
C'est la seule raison pour laquelle l'estimation du rapport (Tableau 11) est
donnée comme un ordre de grandeur et non comme un chiffre.

## Points de vigilance

- **`dgl`** : le code utilise `dgl.dataloading.as_edge_prediction_sampler` et
  `dgl.dataloading.DataLoader`, donc DGL ≥ 1.0. L'environnement `protscape`
  fournit **DGL 2.4**, soit une majeure au-dessus de ce que le code vise : les
  trois API importent et un heterographe passe sur GPU, mais une rupture à
  l'exécution reste possible. Le log horodaté dira où.
- **`goatools`** : absent de l'environnement, et absent de ma premiere liste de
  dependances — je n'avais releve que les imports des fichiers principaux, pas
  ceux de `txgnn/data_splits/`. Le code n'en utilise que deux modules de Python
  pur, `godag.obo_optional_attributes` et `godag.typedef`, importes au chargement
  du module et donc requis même si le decoupage `disease_stratified` ne s'en sert
  pas. `--no-deps` evite que pip fasse remonter `numpy` ou `scipy` et casse torch.
- **Aucun `requirements.txt`** n'est fourni par le depot : toute liste de
  dependances est reconstruite depuis les imports, et peut donc être incomplete.
- **Nom de `kg.csv`** : `TxData` cherche ce nom exact. Sous un autre nom, il
  retelecharge le gigaoctet depuis Dataverse sans rien signaler. `node.csv` et
  `edges.csv` seront de toute facon telecharges si absents.
- **Nom du dossier de découpage** : avec `--test_size 0.3`, `prepare_split`
  écrit dans `disease_stratified_1_frac0.3`, alors que l'exemple du README de
  `train_pkg_u.py` montre `disease_stratified_{seed}` sans suffixe. `prep_cpu.py`
  reproduit la règle exacte et imprime le chemin à réutiliser.
- **Compte et partition** : `cs-433` et `l40s` reprennent le `Sinteract` de
  l'étape 02 du journal. À vérifier avant soumission.
- **`prep_cpu.py` reste hors du clone** : il reçoit le dépôt par `--repo` et
  l'ajoute au chemin d'import, donc rien à recopier après un `git pull`.
- **4 h demandées** : c'est une marge pour une mesure, pas une estimation. Si le
  pré-entraînement dépasse, le log horodaté dira exactement où le temps est parti.

## Relevé du run témoin — job 5236879, 8 déc. 2026

TxGNN sur PrimeKG, graine 1, `--epochs 500 --test_size 0.3`, L40S.

| Poste | Mesure |
|---|---|
| Préparation (graphe, découpage, profils) | ≈ 2 min — dont 9 s pour `sim_all_etypes` |
| Pré-entraînement, 2 époques = 10 280 pas | 55 min 42 (0,325 s/pas) |
| Affinage, 500 époques | 2–3 min (≈ 0,25 s/époque) |
| Évaluation par maladie, 3 relations | ≈ 12 min |
| **Total mur** | **1 h 14 min 32** |
| Mémoire | 11,85 Go / 32 demandés (37 %) |
| CPU | 67,7 % d'efficacité sur 8 cœurs |

Résultat : `Testing Micro AUPRC 0.7771` (AUROC 0,7962 ; macro AUPRC 0,7489).
Publié pour TxGNN/PrimeKG : 0,7990 [0,7904 – 0,8075]. **Hors IC, −2,2 points.**

Évaluation par maladie (base de hasard 0,0071) : contre-indication 0,0846 (1 084 maladies),
indication 0,0517 (1 165), usage hors indication 0,0586 (540).

### Deux corrections à des hypothèses antérieures

1. **Le pré-entraînement n'est pas mutualisable entre graines.** Le graphe pré-entraîné
   vient de `df_train`, donc du découpage, donc de la graine ; et il prend les fiches de
   nœuds en entrée, donc dépend du bras. Chaque couple (bras, graine) paie ses 55 min :
   15 pré-entraînements, pas 3. Soit ≈ 18 h 30 en série.
2. **`train_pkg.py` ne recharge jamais un pré-entraînement existant.** Il appelle
   toujours `model.pretrain(...)` et n'appelle `load_pretrained` qu'après l'affinage,
   pour l'évaluation (l. 105). Relancer le script repaie le pré-entraînement.

### Ce que le script écrit, et ce qu'il n'écrit pas

Écrit : `pretrain/{model.pt, best_model.pt, checkpoint.pt, node_embs.pt, config.pkl}`,
`finetune/{model.pt, node_embs.pt, config.pkl}` (poids de meilleure validation,
via `best_model = deepcopy(model)` à chaque validation améliorée, TxGNN.py:312),
et `test_set` — un pickle de 812 Mo de l'évaluation par maladie, sans extension.

**N'écrit pas** : le `Testing Micro AUPRC`, les AUPRC par relation, les pertes par époque.
Tout cela n'existe que dans le log SLURM. Le log *est* le résultat ; `/scratch` est purgeable.

### Deux régimes d'évaluation, facteur 70 entre leurs bases de hasard

- `finetune` → test équilibré, 1 négatif par positif, hasard = 0,50. C'est le régime du
  0,8264 publié.
- `eval_disease_centric` → 8,83 positifs pour 1 234,85 négatifs par maladie, prévalence
  0,71 %, hasard = 0,0071.

Un « 0,83 » et un « 0,08 » peuvent décrire le même modèle. Toujours énoncer le protocole.
