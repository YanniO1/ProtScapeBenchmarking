# ABMIL « par maladie » sur embeddings ProtScape gelés

*Statut : préparé, AUCUN run lancé au moment de l'écriture de la règle d'analyse (§4). Exploratoire.*

## 1. Question

On demande si la prédiction « ce médicament est-il indiqué pour cette maladie ? » peut se faire **pour une seule
maladie**, en étendant l'ABMIL de ProtScape avec des embeddings **gelés**, sans graphe ni TxGNN.
Dans ProtScape, un gène est un sac de 207 vecteurs de contexte et l'ABMIL le réduit pour prédire si le gène est une cible
thérapeutique d'UNE maladie. Ici l'unité devient le **médicament** : son sac = les vecteurs de contexte de ses protéines cibles.

## 2. Conception

| Élément | Choix |
|---|---|
| Maladie | Parkinson = MONDO:0005180. Dans PrimeKG c'est le nœud groupé « Parkinson disease » (`node_index 28547`, composant `5180` de son `node_id`) ; `find_disease` refuse de choisir s'il y en a 0 ou plusieurs. |
| Positifs | médicament avec une arête `indication` vers la maladie dans `kg1/kg.csv` **entier**. |
| Candidats | médicaments avec ≥ 1 cible (`drug_protein`) couverte par ProtScape (14 782 gènes, appariement par symbole MAJUSCULE, `injection/match.py`). Indépendant de la maladie. |
| Négatifs | candidats sans arête `indication` vers la maladie. Les contre-indiqués / hors AMM restent négatifs (comptés dans le rapport). |
| Sac d'un médicament | toutes les instances (gène cible, contexte) de ses cibles couvertes, **sac plat**, sans mise en commun à deux niveaux. |
| Entrée PRIMAIRE | 1536-d brut de la release (voir §5), standardisé par dimension. |
| Entrée SECONDAIRE | 100-d projetés de `$CAGNN_ROOT/features/` (mêmes instances, alignement vérifié, §5). |
| Tête | ABMIL à portes, att256, 8 têtes : `tanh(Vx)·sigmoid(Ux)` → 256, `w` → 8, softmax sur les instances du sac, somme pondérée par tête, **concaténation des 8 têtes** (8·D), classifieur linéaire → 1 logit. Concaténation (et non moyenne comme le bras D) parce que le classifieur linéaire de la release a une entrée `8·3072+…`. Sans biais dans V/U/w, comme `injection/abmil.py`. Calcul sans matérialiser les 8 vecteurs (le classifieur est linéaire) ; équivalence testée contre la version littérale. |
| Perte / optimiseur | BCE avec **rééchantillonnage de négatifs à chaque époque** (tous les positifs + 10× négatifs, `pos_weight=10`), Adam `lr=1e-4`, `weight_decay=1e-4` (noms de la release), 100 époques max, patience 15, lots de 32. Identiques pour toutes les variantes. |
| Validation | pli interne dans l'entraînement, groupé comme l'externe ; arrêt sur la perte de validation **équilibrée**. Le pli de test ne sert jamais à régler. |

### Variantes (mêmes plis, mêmes graines)

* **(a)** ABMIL, vecteurs réels.
* **(b)** moyenne : le même modèle avec `a_ih = 1/n` (même classifieur, même init) — la seule différence est la pondération.
* **(c)** ABMIL, vecteurs **permutés entre gènes** : même schéma que le bras B (`cyclic_derangement`, un seul cycle, aucun point fixe), sacs déplacés **en entier**, graine = graine de validation croisée. Conserve le multiensemble de vecteurs et le nombre de cibles par médicament. **Ne conserve pas** la taille de sac d'un médicament (il reçoit les sacs d'autres gènes) : c'est inhérent à une permutation entre gènes de tailles différentes ; l'écart est imprimé (`size_shift`). La demande disait « garde les tailles de sac » : c'est vrai du multiensemble des sacs de gènes, faux de la somme par médicament.
* **(d)** ABMIL, **un vecteur gaussien fixe par gène** répété sur la taille de son sac (tailles conservées). Échelle : les entrées de TOUTES les variantes sont standardisées (σ=1 par dimension) ; N(0,1) est donc l'échelle des vecteurs réels. Un σ≈0,0085 (Xavier du graphe) aurait une échelle sans rapport avec ces entrées ; écart assumé avec la lettre de la demande.
* **(e)** base de popularité, sans embeddings : régression logistique (classes équilibrées) sur `log1p(nb d'indications pour d'AUTRES maladies)` et `log1p(nb de cibles couvertes)`. Le premier terme EXCLUT la maladie visée.

### Garde anti-fuite
Sels et dérivés ont le même ensemble de cibles donc le même sac. Plis externes : `StratifiedGroupKFold` groupé par **signature = ensemble des cibles couvertes** (l'identité du sac). Une assertion dans le run vérifie qu'aucune signature n'est dans deux plis ; elle est aussi testée.

### Métriques (par pli, par graine)
* **PRIMAIRE** : AUPRC sur une liste équilibrée (tous les positifs du pli de test + autant de négatifs du pli de test), moyenne de **10 tirages** de négatifs. Tirages fixés par `(graine de négatifs 0, graine CV, pli, tirage)` : **identiques pour toutes les variantes**. Hasard : 0,5 est une **limite** ; pour peu de positifs par pli, l'AUPRC attendue d'un ordre aléatoire est plus haute (k=1 : 0,75 exactement ; k≈5 : ~0,6). Elle est calculée (`balanced_chance`) et imprimée à côté de chaque valeur.
* **SECONDAIRES** : AUPRC et AUROC sur tout le pool du pli, avec la **prévalence** (= hasard de l'AUPRC) à côté ; AP@10 et Recall@10 (conventions de `eval/paper_metric.py`).
* Répétition : validation croisée stratifiée groupée à 5 plis × 5 graines.

## 3. Candidats, positifs (comptes sur les vraies données, sans modèle)

Sortie de `scripts/per_disease_prepare.py --labels-only` :

| | |
|---|---|
| médicaments avec une cible dans le KG | 6 282 |
| écartés (aucune cible couverte) | 134 |
| **candidats** | **6 148** |
| **positifs Parkinson parmi les candidats** | **26** (sur 27 indications du KG ; 1 médicament écarté) |
| négatifs | 6 122, dont 38 contre-indiqués / hors AMM pour Parkinson |
| prévalence | 0,0042 |
| cibles couvertes par médicament | moyenne 3,73, médiane 1 |
| taille de sac (instances) | moyenne 323,4, médiane 140, max 26 689 |
| gènes cibles distincts / instances 1536-d | 2 793 / 237 017 (1,46 Go en float32) |

Avec 26 positifs, un pli de test en contient ≈ 5 : **le bruit est très grand** (voir §6).

## 4. RÈGLE D'ANALYSE (écrite avant tout run ; ne sera pas modifiée après les résultats)

* **Contrastes primaires**, appariés par graine et par pli, sur la métrique PRIMAIRE (AUPRC équilibrée) :
  **(a) − (c)** (ABMIL réel moins permuté) et **(a) − (b)** (ABMIL moins moyenne).
* **« Démontré »** seulement si la différence appariée moyenne est **≥ 0,03 d'AUPRC** ET si l'intervalle de confiance bootstrap à 95 %
  (percentile, 2 000 réplicats) **exclut 0**. Le bootstrap rééchantillonne les **médicaments positifs** (avec remise), pas seulement
  les graines : les graines réutilisent les mêmes médicaments et sous-estiment la variance. Implémentation : un positif tiré `m` fois pèse `m`
  dans l'AP pondérée de chaque liste, les négatifs pèsent `Σm / n_neg` (la liste reste équilibrée) ; un pli sans positif tiré est ignoré.
* Le seuil 0,03 est une **heuristique fixée avant les données**, car le plancher de bruit est inconnu.
* **Toutes** les variantes et toutes les graines sont rapportées, quel que soit le résultat. **Aucun réglage après les résultats**
  (les constantes d'entraînement de §2 sont fixées ici).
* **Maladies secondaires, exploratoires**, choisies **par le seul nombre de positifs candidats**, hors Parkinson, avant tout résultat
  (égalités → plus petit `node_index`) : 

  | node_index | maladie | positifs candidats |
  |---|---|---|
  | 33577 | hypertensive disorder | 94 |
  | 36035 | hypertension | 94 |
  | 37888 | allergic rhinitis | 77 |
  | 83791 | vasomotor rhinitis | 77 |
  | 29078 | rheumatoid arthritis | 63 |

  Toutes sont rapportées. **Réserve connue** : les paires (hypertensive disorder, hypertension) et (allergic rhinitis, vasomotor rhinitis) ont
  les mêmes comptes et sont probablement quasi redondantes ; la règle « par le compte seul » est appliquée à la lettre, sans dédoublonnage.
* **Pas de comparaison tête-à-tête avec TxGNN ni CellAwareGNN** : ces modèles voient les indications de la maladie différemment à l'entraînement (graphe, découpage maladie par maladie, prototypes). Seule limite énoncée.

## 5. Données 1536-d (où, quel type, quelle taille)

* Fichier : `$CAGNN_BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt`, 6 887 610 577 octets.
* Contenu : `embeddings` = 207 tenseurs **float32** `(n_protéines_du_contexte, 1536)` (ex. contexte 140 : 6 578 × 1 536), `protein_names`, `cell_ids` (entiers). 1 118 253 instances.
* Lu en `mmap` avec `weights_only=True`, uniquement les lignes des gènes cibles (`perdisease/extract.py`).
* **Vérifié (sonde de 60 gènes)** : les instances 100-d de `features/instances.npy` sont exactement `(x1536 @ proj − shift) · scale` (écart max 0,0), et les contextes coïncident instance par instance.

## 6. Limites

* **Peu de positifs** (26 pour Parkinson) : ≈ 5 par pli de test ; l'AUPRC équilibrée d'un pli varie énormément. Le bootstrap sur les médicaments le montre, il ne le corrige pas.
* **Échelle d'entrée** : standardisation par dimension calculée sur les instances des gènes cibles (sans étiquette, mais transductive).
* **Permutation** : la taille de sac par médicament n'est pas conservée (§2 variante c).
* **Tête ≠ release** : opérateur de même famille, pas les poids distribués.
* **Négatifs** : « sans indication » n'est pas « inefficace » ; des indications manquantes au KG sont comptées négatives.
* **Pas de comparaison au GNN** (§4).
* **Hasard** : `balanced_chance(k)` sur la liste équilibrée (0,5 seulement quand k est grand), la prévalence sur le pool.
* **(c) ne détruit pas l'identité des gènes** : la permutation est une bijection gène → vecteur, donc un médicament de test qui partage des cibles avec l'entraînement (cas fréquent) peut encore être reconnu par ses vecteurs permutés. Le contraste (a) − (c) mesure donc le contenu biologique **au-delà d'un simple code d'identité de gène**, pas « embeddings vs rien » ; (d) (code aléatoire fixe) est le même type de témoin d'identité, et (e) le témoin sans embeddings.

## 7. Ce qui a été exécuté / non exécuté (au moment de la livraison)

**Exécuté** : `tests/test_perdisease.py` (29 tests OK, CPU) ; `per_disease_prepare.py --labels-only` (comptes du §3) ; extraction complète du cache
(`$CAGNN_ROOT/per_disease/cache`, 237 017 instances, 1,46 Go, ~1 min, pic non mesuré) ; sonde d'alignement 1536-d ↔ 100-d (écart 0,0) ;
**essai de fumée CPU** `per_disease_run.py --seed 1 --only-folds 0 --max-epochs 2` (5 variantes, 1 pli, 2 époques, 4 min 26 s, pic mémoire 4,5 Go) :
il prouve que la chaîne tourne de bout en bout, **ses chiffres ne sont pas des résultats** (2 époques, 1 pli) et n'ont servi à aucun réglage.
**Non exécuté** : tout entraînement complet, sur GPU ou non ; `per_disease_analyze.py` sur de vrais `oof_*.npz` complets (testé seulement via `evalmetrics` synthétique) ; la source 100-d ; les maladies secondaires.
