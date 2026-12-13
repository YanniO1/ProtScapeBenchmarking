# ABMIL pour les bras D et E : deux options (non tranchées)

Note de travail du 2026-12-09. Les chiffres de `00-contexte.md` sont repris tels quels (§2.3, §7, §8).
Ce qui vient de l'inspection des fichiers de la release est marqué **[mesuré]** ; le reste est une
inférence ou un calcul, et le dit. **Aucune option n'est choisie ici.**

## Les deux options

| | (a) ABMIL à 100 dimensions | (b) Attention de la release, 1 536 dimensions, gelée |
|---|---|---|
| Principe | Attention après la projection aléatoire 1536 → 100 (§7.2), sur des instances de 100 dim. | Poids d'attention calculés sur les vecteurs de 1 536 dim de chaque gène ; moyenne pondérée du sac ; puis la même projection 1536 → 100 que pour B et C. |
| Paramètres ajoutés à TxGNN | **53 248** (+5,2 % sur 1 015 000, §2.3) | **0** : l'attention est calculée hors ligne. |
| Bras D | ABMIL à poids aléatoires **figés**, sur 100 dim. | Table de features précalculée, statique, comme C. Aucun gradient, aucune mémoire GPU supplémentaire. |
| Bras E | ABMIL **entraîné** à l'affinage : le gradient de la perte médicament–maladie atteint l'attention (§7.3, §7.4). | **Pas défini tel quel** : sans paramètre ajouté, il n'y a rien à entraîner, donc E = D. Voir ci-dessous. |

### Bras D en option (a) : proche de C

Un ABMIL à poids aléatoires figés produit des logits d'attention petits, donc un softmax proche de
l'uniforme, donc une moyenne pondérée proche de la moyenne : **D serait presque identique à C**, et le
contraste D − C (« l'attention contre la moyenne », §8) ne mesurerait presque rien.

Mesure indicative **[mesuré, mon `abmil.py`, poids PyTorch par défaut, un sac de 70 instances
gaussiennes]** : plus grand poids d'attention rapporté à l'uniforme 1/70 = 1,003 si les instances ont
un écart-type de 0,0085 (l'échelle Xavier visée), 1,04 à 0,1, 1,38 à 1,0. L'écart relatif entre la
sortie et la moyenne simple vaut 0,001, 0,007 et 0,057. Le résultat dépend donc de l'échelle des
instances en entrée d'ABMIL ; **l'échelle réelle des instances ProtScape projetées n'a pas été mesurée**
(`build_features.py` n'a pas été exécuté).

### Bras E en option (b)

Deux voies, qu'il faudra distinguer dans le rapport :

1. **E = D** (attention gelée, rien à entraîner) : le bras E disparaît du plan, il reste 4 bras.
2. **Dégeler l'attention** : il faut alors recalculer l'attention à chaque itération sur les sacs de
   1 536 dim (§7.4, point 2), donc les garder en mémoire. Ordre de grandeur **[calcul, non vérifié]** :
   le fichier d'embeddings pèse 6 887 610 577 o, soit environ 1,12 M de vecteurs de 1 536 dim si le
   stockage est en float32 (dtype non vérifié), donc de l'ordre de 6,9 Go. Paramètres entraînés :
   789 000 pour une tête de même forme à 1 536 dim (2×(1536×256+256) + 256×8+8 ; calcul), soit +78 %
   sur 1 015 000, contre +5,2 % en (a). Le gradient n'atteint l'attention qu'à l'affinage (§7.3).

## Ce que montrent les fichiers `fold_*.pt` (inspection en lecture seule, `weights_only=True`, CPU)

Ceci modifie la lecture de l'option (b) telle qu'elle est formulée :

- **[mesuré]** L'attention de la release prend **3 072** dimensions en entrée
  (`attention.v_layer.weight` : 256 × 3 072), pas 1 536. Elle ne s'applique donc pas telle quelle à un
  vecteur de gène de 1 536 dim. 3 072 = 2 × 1 536 ; `cell_embeddings.pt` est (207, 1 536). Il est
  **plausible** que l'entrée soit une concaténation gène + contexte, mais les fichiers ne le disent pas.
- **[mesuré]** Un fichier ne contient pas qu'un ABMIL : attention 1 575 432 paramètres, projection
  contextuelle `ctx_proj` 18 880 512 (deux couches 3 072 × 3 072), normalisation et classifieur linéaire
  81 409 ; total 20 537 353. La couche `norm`/`classifier` a une entrée de 27 136 = 8 × 3 072 + 2 560,
  où 2 560 est la dimension ESM2-3B (la release contient `gene_protein_embeddings_esm2_3B_layer33.plk`).
- **[mesuré]** Un seul jeu de modèles est distribué : **Parkinson (MONDO_0005180)**, 5 plis. Pas 15.
  Le nom indique ABMIL **à 8 têtes, att256, dropout progressif PDL (pmax 0,5), fusion ESM2**
  (« ABMIL-PDL Contextual + ESM2 » dans `selected_configuration.csv`). L'attention est donc propre à
  une maladie et entraînée sur ses étiquettes.
- **[mesuré]** Les poids sont proches de leur initialisation PyTorch par défaut : écart-type 0,01047
  contre 0,01042 attendu, cosinus entre plis ≈ 0, 1 à 2 % des poids seulement hors de l'intervalle
  d'initialisation, `norm.weight` ∈ [0,996 ; 1,007]. Je ne conclus pas sur ce que cela implique pour la
  qualité de l'attention apprise ; cela veut dire qu'elle pourrait elle aussi être proche de l'uniforme,
  **ce qui n'a pas été mesuré sur de vraies instances**.

## À trancher

- Si (b) doit utiliser l'attention de la release, il faut décider quoi mettre dans les 3 072 entrées, et
  quel pli (les 5 plis sont indépendants) ; sinon (b) signifie « entraîner une nouvelle attention à
  1 536 dim », ce qui n'est plus « l'attention de la release ».
- Les étiquettes d'entraînement de ces poids sont « protéine cible thérapeutique de Parkinson » : voir
  le rapport d'inspection pour ce qui est (et n'est pas) documenté sur le recouvrement avec nos arêtes
  médicament–maladie de test. Aucune conclusion n'est tirée ici.
