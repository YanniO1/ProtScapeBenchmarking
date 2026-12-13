# Métrique « par maladie » de l'article CellAwareGNN

Date : 2026-12-10. Prépare l'évaluation des modèles sauvegardés avec la métrique décrite dans la section « Evaluation metrics » de l'article.
**Rien n'a été exécuté sur GPU** : le script de scoring est écrit, non testé sur un modèle réel.

## Définition (article) et nos choix là où l'article ne précise pas

Pour chaque maladie de test avec `k` indications de test : ces `k` médicaments + `k` médicaments négatifs tirés au hasard ; AUPRC sur cette liste de `2k` ; moyenne sur les maladies. Relation `indication` seulement.

| Point | Choix | Pourquoi / effet |
|---|---|---|
| **Réservoir de négatifs** | tous les nœuds `drug` du graphe (7 957), moins les médicaments ayant une arête `indication` avec cette maladie **dans le KG complet** (train ∪ valid ∪ test) | l'article ne précise pas le réservoir. L'union des découpages est le KG entier : l'exclusion ne dépend ni de la graine ni du découpage. Les médicaments contre-indiqués ou `off-label` pour la maladie restent éligibles (33 243 arêtes concernées dans le KG) ; `--also-exclude contraindication "off-label use"` les retire. `--pool indicated` restreint aux médicaments ayant au moins une indication. |
| **Tirage** | `default_rng([graine_négatifs, tirage, maladie])`, graine fixe 0, 10 tirages | mêmes négatifs pour tous les modèles et toutes les graines d'entraînement (le jeu de test est identique pour les 5 graines : les cinq `test.csv` sont identiques octet pour octet). |
| **AUPRC** | `average_precision_score` (précision moyenne), égalités de score groupées | l'article ne dit pas si c'est l'aire trapézoïdale. |
| **AP@K, Recall@K, MRR@10** | `AP@K = Σ P(i)·rel(i) / min(K, k)` ; `Recall@K = positifs dans le top K / k` ; `MRR@10 = 1/rang du premier positif` si ≤ 10 sinon 0 ; `K` plafonné à `2k` | pour `k = 1` la liste a 2 éléments : Recall@5 = 1 quoi qu'il arrive. Égalités de score départagées au hasard (graine fixe), et la colonne `tie_pos_neg` marque les listes où un positif et un négatif ont exactement le même score. |
| **Sens** | `(drug, indication, disease)` et séparément `(disease, rev_indication, drug)`, un passage chacun | le prédicteur remplace en place l'embedding des maladies (prototypes) relation après relation : un graphe à deux sens mélangerait les deux. |
| **Référence aléatoire** | mêmes listes, 30 ordres uniformes par liste, ligne `RANDOM` | situe les modèles (pour `k = 1` : 0,75). |

## Vérifié sur les vraies données (CPU, sans modèle)

Jeu de test de la graine 1 : **1 165 maladies**, `k` = **2,82 ± 3,27** (écart-type avec ddof = 1), `k` max 34 ; article : 1 169 maladies, 2,8 ± 3,2.
3 280 arêtes `indication` de test, toutes aussi présentes dans le KG ; 11 650 listes (10 tirages) ; réservoir de 7 854 à 7 957 candidats par maladie ; aucun positif de test dans les négatifs.

## Sorties (sous `$CAGNN_ROOT/diagnostic/paper_metric/`)

- `rows_seed{s}.csv` : une ligne par (bras, sens, maladie, tirage) : `arm, seed, direction, draw, disease, k, n_list, auprc, ap5, ap10, recall5, recall10, mrr10, tie_pos_neg`. `disease` est l'indice de nœud PrimeKG (pour les sous-ensembles de maladies).
- `rows_random.csv` : le classement aléatoire sur les mêmes listes.
- `pooled_seed{s}.csv` : AUPRC micro poolée recalculée sur le même modèle (toutes relations, les deux sens, comme dans les journaux), valeur du journal, différence. Les négatifs diffèrent de ceux de l'entraînement (tirés au hasard) : une petite différence est attendue.
- `lists_seed{s}.txt` : nombre de maladies, moyenne et écart-type de `k`, réservoir, paramètres.
- `summary.csv` (`--aggregate`, CPU) : par bras et sens, moyenne sur les maladies puis les tirages, puis moyenne et écart-type sur les graines.

## Ce qui est testé et ce qui ne l'est pas

**Testé** (`tests/test_paper_metric.py`, 22 tests, CPU) : cas jouets calculés à la main (AUPRC 5/6, Recall@5, AP@5, MRR@10) ; accord avec scikit-learn sur 200 listes avec beaucoup d'égalités ; un modèle aléatoire avec `k = 1` donne 0,75 (énumération exacte, Monte-Carlo, et sur 2 000 maladies) ; négatifs sans indication connue ni positif de test, identiques quel que soit l'ordre des maladies ; un oracle donne 1 ; des scores tous égaux donnent 0,5 ; une paire manquante est une erreur. Découverte des modèles, lecture des journaux et agrégation ont été exécutées sur CPU.

**Non testé** : le chargement et le scoring sur un vrai modèle (aucun GPU, mémoire de session limitée à 8 Go) : `load_state_dict` strict pour D, J, K, le passage du prédicteur sur le graphe d'évaluation, la garde sur le nombre de nœuds interrogés, et la recomputation de l'AUPRC poolée.
