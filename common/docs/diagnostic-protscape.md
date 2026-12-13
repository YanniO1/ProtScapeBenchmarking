# Diagnostic : pourquoi les bras ProtScape ne battent-ils pas la référence ? (graine 1)

Date : 2026-12-09. Phase 1 = lecture seule, CPU, sans job. Rien n'a été écrit dans `runs/`, `logs/` ni `features/`.
Scripts : `scripts/diagnostic/t1…t4` (`python -I`, `weights_only=True`, `mmap`). Aucun code d'entraînement modifié.

**Point de départ (donné, graine 1, AUPRC micro)** : A 0,7976 · B 0,7967 · C 0,7977 · D 0,7904.
Ce sont des **différences de 0,0001 à 0,0009 entre A, B et C**. Nous n'avons **pas** (encore) la variance entre graines : tant que les
graines 2 et 3 ne sont pas finies, on ne peut pas dire que ces écarts sont autre chose que du bruit. D est à −0,0072 de A.
Cette section est une **valeur donnée, non mesurée ici**.

## Tableau des tests

| Test | Mesure | Valeur | Conclusion (1 phrase) |
|---|---|---|---|
| 1 | `‖inp[couverts] − mean.npy‖_F`, modèle C pré-entraîné et affiné | **0** (max abs 0) | Les features arrivent au modèle et ne sont ni réinitialisées ni modifiées ; le montage lit bien ce qu'on a injecté. |
| 1 | idem pour B (permuté) et A | B : 14,59 ; A : 14,60 (`‖mean‖_F` = 10,32) | B contient bien les mêmes vecteurs permutés (différents de C) et A des Xavier. |
| 1 | somme de contrôle des 12 828 non couverts | −7,2962800754 dans A, B, C (diff. de norme 0) | Les non couverts sont identiques entre bras, comme prévu. |
| 2 | cosinus de paires aléatoires (2·10⁶) | ProtScape : moy 0,0024, écart-type **0,1544**, q1 % −0,338, q50 % −0,0015, q99 % 0,387 ; Xavier tiré : 0,00002, **0,1000**, −0,232, 0,0001, 0,232 | Les gènes ProtScape sont plus corrélés entre eux que du hasard (écart-type ×1,54), sans que ce soit extrême. |
| 2 | rang effectif (exp. de l'entropie de s/Σs) | ProtScape **89,88**/100 ; Xavier 99,92 ; Xavier réel de A 99,91 | Le rang est réduit d'environ 10 %, pas effondré. |
| 2 | variance expliquée par PC1 / 5 / 20 | ProtScape 0,110 / 0,259 / 0,556 ; Xavier 0,012 / 0,057 / 0,223 | ProtScape concentre sa variance dans quelques directions (PC1 ×9,5 le hasard). |
| 2 | paires non ordonnées avec cos > 0,9 / 0,5 / 0,3 (sur 109 246 371) | ProtScape 1 893 / 276 813 / 3 376 595 ; Xavier tiré 0 / 8 / 130 894 | Il existe des quasi-doublons (1 893 paires > 0,9, 0 en Xavier) mais ils restent rares (0,0017 % des paires). |
| 3 | AUROC « même voie vs hasard » (cosinus), 2 006 gènes, 54 363 paires de chaque | (a) 1 536 dim brut **0,666** [0,663 ; 0,669] ; (a) centré **0,784** [0,782 ; 0,787] ; (a′) PCA-100 de (a) **0,784** ; (b) `mean.npy` 100 dim **0,737** [0,735 ; 0,740] ; (c) Xavier réel de A **0,497** [0,493 ; 0,501] | L'information de voie existe (0,78), elle survit en grande partie à la projection aléatoire (0,74) et le Xavier est à 0,5 comme attendu. |
| 4 | médicaments des arêtes drug–disease de test avec ≥1 voisin protéique couvert | 0,848 (1 599 médicaments) ; 85,2 % ont ≥1 voisin | La couverture des médicaments est bonne. |
| 4 | maladies avec ≥1 voisin couvert | 0,656 (2 054 maladies) ; 66,1 % ont ≥1 voisin | 34 % des maladies n'ont aucun voisin protéique dans le KG ; seules 0,5 point de plus ont des voisins mais aucun couvert. |
| 4 | voisins couverts moyens par médicament / par maladie | 6,69 (médiane 4) / 24,26 (médiane 3) | Distribution très asymétrique chez les maladies. |
| 4 | arêtes de test dont médicament ET maladie ont un voisin couvert | **0,688** ; médicament seul 0,906 ; maladie seule 0,757 ; aucun 0,025 | Environ 69 % des arêtes de test voient de l'information ProtScape aux deux extrémités. |
| 4 | part des arêtes `drug_protein`/`disease_protein` du KG dont la protéine est couverte | **0,9015** / **0,9056** (couverture globale des nœuds : 14 782/27 610 = 0,535) | Les gènes couverts sont ceux qui ont des arêtes : la couverture n'est pas hors cible, elle est au contraire concentrée sur les gènes connectés. |

## Détail et réserves, test par test

### Test 1 : les features arrivent-elles au modèle ?
*Code lu (mesuré, lecture du code réel)* :
- `utils.initialize_node_embedding` (appelé par `model_initialize`, `TxGNN.py:95`) crée `G.nodes[ntype].data['inp']` = `nn.Parameter(..., requires_grad=False)` Xavier : **gelé**, pas de `ParameterDict` `self.emb`.
- `HeteroRGCN.forward_minibatch` (`model.py:509`) lit `blocks[0].srcdata['inp']` ; `forward` (`model.py:521`) lit `G.nodes[ntype].data['inp']`. La première couche ne lit donc que `inp`.
- `finetune` ne réinitialise pas `inp`. `load_pretrained` appelle `model_initialize` (qui retire un Xavier neuf) puis recharge `node_embs.pt` ; `train.py` ne l'appelle qu'après le finetune et seulement si `--disease_eval`, donc pas avant l'entraînement.
- `save_model` écrit `node_embs.pt` = `G.nodes[ntype].data['inp']` tel quel.

*Mesure* : `node_embs.pt` chargés en CPU avec `weights_only=True` (`requires_grad=False`, 27 610 lignes, écart-type 0,008488 pour A…C). Pour C (pré-entraînement et finetune) : écart-type des 14 782 lignes couvertes 0,008486 = écart-type de `mean.npy`, différence nulle.
*Limite* : c'est la valeur **sauvegardée** de `inp` ; que la couche la lise est établi par le code (lignes ci-dessus), pas par une trace d'exécution. Pour D les features sont recalculées à chaque passage par l'attention ; non testé ici (modèle D sans attention sauvegardable comme `node_embs`).
*Remarque* : l'écart-type de l'ensemble de A (0,008495) correspond à sqrt(2/(100+27610)), qui confirme 27 610 nœuds (voir `known-limitations.md`).

### Test 2 : discriminabilité
Hypothèse « les features ProtScape sont plus corrélées que du hasard, donc moins bonnes comme identifiants » : **soutenue en direction, faible en amplitude**. Le rang effectif reste de 89,9 ; les lignes sont de norme plus variable (coefficient de variation 0,325 contre 0,045 pour Xavier). Le centrage par colonne a été fait à la construction (le vecteur moyen vaut 1,5·10⁻⁸ de la norme des lignes), d'où brut = centré.
*Non testé* : que cette corrélation **nuise** réellement à l'entraînement.

### Test 3 : l'information fonctionnelle survit-elle ?
Échantillon : 2 006 gènes couverts tirés par 126 voies `pathway_protein` (5 à 100 gènes couverts), graine 0. Paires « même voie » : 54 363 ; paires « hasard » : même nombre, **excluant toute paire partageant une voie quelconque** du KG. Moyenne par gène sur ses 79 instances médianes (0 gène sans instance), lue en `mmap`, 134 s.
- (a) brut 0,666 < (a) centré 0,784 : le brut est dominé par une composante commune (cos moyen 0,31 pour le hasard) ; le centrage par colonne (sur l'échantillon) la retire.
- (a′) PCA-100 = 0,784 : 100 dimensions suffisent à garder tout le signal ; la perte n'est pas due à la dimension.
- (b) 0,737 : la **projection aléatoire** 1 536 → 100 perd 0,047 d'AUROC par rapport à la meilleure projection à 100 dim (PCA). Le centrage de (b) est sur les 14 782 gènes et non sur l'échantillon (différence de protocole mineure).
*Réserves* : (i) deux gènes d'une même voie peuvent être des paralogues dont l'embedding est proche pour une autre raison ; (ii) ce test ne dit pas si cette information est **déjà dans le graphe** (les arêtes `pathway_protein` y sont) ; (iii) un seul tirage d'échantillon.

### Test 4 : couverture
Test de la graine 1 (`testset_pkg_seed1/test_edges_nodeid.csv`, 1 754 931 arêtes, dont **13 786 drug–disease** : 3 280 indication, 9 571 contraindication, 935 off-label). Relation par relation : couverture des médicaments 0,832 (indication), 0,891 (contraindication) ; des maladies 0,676 / 0,733. Je n'ai retenu que les relations sans préfixe `rev_`.
Le fichier contient aussi 24 404 arêtes `disease_protein` et 7 650 `drug_protein` de test, cohérentes avec la lecture du §4.2 (arêtes structurelles aussi cachées dans l'export) ; **non analysé ici**.

## Classement des hypothèses

| # | Hypothèse | Soutien | Contre | État |
|---|---|---|---|---|
| 1 | **Information déjà dans le graphe** | Les arêtes `pathway_protein`, `protein_protein`, `disease_protein`, `drug_protein` portent déjà la similarité fonctionnelle ; 90 % des arêtes drug/disease–protein pointent vers un gène couvert, donc le GNN reçoit déjà ce signal par message passing. Les écarts A/B/C sont ≤ 0,001. | Non mesuré : aucun test n'a retiré cette information du graphe. | **la plus plausible, non testée** |
| 2 | Features peu discriminantes comme identifiants | Écart-type des cosinus ×1,54, rang effectif 89,9, PC1 11 % ; 1 893 paires > 0,9. | Rang élevé, quasi-doublons rares ; effet sur l'entraînement non mesuré. | possible, faible |
| 3 | Information perdue à la projection | La projection aléatoire perd 0,047 d'AUROC (0,784 → 0,737). | Il reste 0,737 contre 0,497 pour le Xavier : l'information de voie est présente à 100 dim. | écartée comme cause principale, perte partielle mesurée |
| 4 | Couverture hors cible | — | 90 % des arêtes drug/disease–protein pointent vers un gène couvert ; 69 % des arêtes de test ont un voisin couvert aux deux extrémités ; mais 34 % des maladies de test n'ont aucun voisin protéique dans le KG (donc rien à couvrir). | écartée |
| 5 | Le montage ne lit pas les features | — | `inp` sauvegardé = `mean.npy` à 0 près (C) ; le code lit `inp` | écartée (sauf D, non vérifié) |
| 6 | Écarts = bruit de graine | A/B/C à 0,0001–0,0009 près | Variance entre graines **inconnue** ; graines 2 et 3 en cours | non testée, à lever avant toute conclusion |

D (−0,0072) n'est pas expliqué par ces tests : la nature de son écart (attention entraînée à l'affinage après un pré-entraînement avec des poids aléatoires, voir `abmil-pretrain-gap.md`) reste une **supposition** non mesurée ici.

## Mise à jour : bras F et G, exploratoires

Après les graines 2 et 3 (AUPRC micro, moyenne des 3 graines : A 0,7894 · B 0,7894 · C 0,7934 · D 0,7874 ; écart-type de A entre graines 0,0074),
les bras **F « constant »** et **G « ProtScape + hasard »** ont été décidés. **Ils sont exploratoires** : choisis après avoir vu les résultats,
donc à ne pas lire comme des comparaisons pré-enregistrées. Sur les graines 2 et 3, les écarts entre A, B, C et D (≤ 0,004) sont inférieurs à
l'écart-type de A entre graines (0,0074) : valeurs **données**, non recalculées ici.

- **F** : vecteur constant = moyenne des Xavier de A (même graine), **remise à l'échelle** pour que sa valeur quadratique moyenne égale l'écart-type
  du Xavier de A. Sans cette remise, la moyenne brute de 27 610 tirages est environ 166 fois plus petite que le Xavier (1/√27 610) : on
  mesurerait « entrées écrasées » et non « pas d'identifiants ». Écart à la suggestion « la moyenne brute » : choisi et signalé, `rescale=False` la redonne.
- **G** : `(Xavier de A + mean.npy)/√2` sur les couverts. Les deux termes ont déjà l'écart-type cible `s` ; indépendants, `var(X+M) = 2s²`, donc diviser par √2
  garde `s²` et donne 50/50 en variance. Vérifié : écart-type du mélange 0,008494 contre 0,008492 pour le Xavier sur les mêmes nœuds (câblage sur les vraies
  données) et 0,008482 contre la cible 0,008486 avec le vrai `mean.npy` (test unitaire, tolérance 1 % sur la variance). L'identité suppose X et M non corrélés (non testé au-delà de ces mesures).
- Non couverts de G : 12 828 lignes identiques au Xavier de A, somme de contrôle identique (vérifié).
- Indices `25 + (graine−1)·2 + (0 pour F, 1 pour G)` ; graines 1 à 3 : `--array=25-30%4`. Rien n'est soumis.

## Écarter un bug d'implémentation : trace, sensibilité, contrôle positif (2026-12-10)

Question : F ≈ A (valeur donnée) ne distingue pas « le modèle n'utilise pas les vecteurs de gènes » de « les vecteurs n'arrivent pas au calcul ».

### 1) Trace d'exécution (MESURÉ, CPU, lecture seule) : `scripts/diagnostic/t5_trace_first_layer.py`

Méthode : `model.pt` et `node_embs.pt` chargés avec `weights_only=True` ; vraies couches `HeteroRGCNLayer` (poids du modèle sauvegardé) ;
appel du **vrai** `HeteroRGCN.forward(..., return_h=True)` (le prédicteur n'est pas nécessaire, `h` est rendu avant lui), avec un `forward_pre_hook`
sur `layer1`. Sous-graphe : jusqu'à 4 000 arêtes réelles par relation du kg1 (157 179 arêtes, 129 312 nœuds, 50 types d'arêtes), ids réels,
`inp` = `node_embs.pt`. *Le prédicteur DistMult et le chargement du split ne sont pas exercés ici.*

| | Modèle C (seed 1) | Modèle A (reimport) |
|---|---|---|
| entrée de `layer1` pour `gene/protein` = `G.nodes['gene/protein'].data['inp']` | **oui** : même stockage mémoire (`data_ptr` égal) et `torch.equal` | **oui** (idem) |
| forme / écart-type / norme de Frobenius | (27 610, 100) / 0,008488 / 14,103 | (27 610, 100) / 0,008495 / 14,114 |
| norme moyenne d'une ligne | 0,0826 | 0,0849 |
| sortie de couche 2 des gènes, `inp`→0 : ‖h′−h‖/‖h‖ | 0,361 | 0,189 |
| idem, lignes de `inp` mélangées entre gènes | 0,423 | 0,215 |
| idem, `inp`×10 | 2,896 | 1,526 |
| idem, `inp` = 0 sur tous les AUTRES types | 0,272 | 0,348 |

**Conclusion : l'entrée de la première couche est bien `inp`, et ses valeurs changent la sortie (mécanique).** Ce n'est pas une mesure de performance :
le sous-graphe est un échantillon (degrés bien plus faibles que dans le graphe complet), une seule coupe, et les sorties perturbées sont hors distribution.
Une écriture « le montage n'envoie pas les vecteurs » est donc écartée ; « le modèle les utilise pour *prédire* » ne l'est pas.

**Point de structure à connaître** (lu dans `HeteroRGCNLayer.forward`, `model.py:398`) : il n'y a **pas de connexion à soi-même** ; la sortie d'un nœud est la moyenne des
messages de ses **voisins** (`fn.mean`). L'`inp` d'un gène n'entre donc que dans la représentation de ses voisins (médicaments par `drug_protein`,
maladies par `disease_protein`, autres gènes…). Les nœuds évalués sont des médicaments et des maladies : le vecteur d'un gène ne les atteint qu'à travers
les gènes voisins. Un médicament ou une maladie sans voisin protéique ne reçoit aucune information de gène (voir test 4 : 15 % des médicaments, 34 % des maladies de test).

### 2) Sensibilité à l'évaluation (DÉCRIT, NON EXÉCUTÉ, NON TESTÉ)

*Mesure.* Sur les modèles affinés A et C (graine 1), évaluer le **même** modèle avec `inp` des `gene/protein` remplacé par (a) les lignes mélangées entre les 27 610 gènes, (b) des zéros,
puis calculer l'AUPRC micro de test ; les autres types gardent leur `inp`. Aucun réentraînement.
*Fichiers.* `scripts/diagnostic/t6_eval_sensitivity.py` et `slurm/diagnostic_eval_sensitivity.sbatch` (écrits, **jamais exécutés**, ni soumis). Le script est **non testé** : il ne peut pas tourner
sous 8 Go (chargement du kg1 + passage plein-graphe) et reprend l'API de `TxGNN.py` lue, pas exécutée.
*Commande (sur ta demande).* `sbatch slurm/diagnostic_eval_sensitivity.sbatch` (`--gres=gpu:1`, 24 Go, 45 min max).
*Coût.* ≈ **0,25 GPU-h** (estimation non mesurée : quelques minutes de chargement, puis 2 modèles × 3 tirages de négatifs × 3 variantes = 18 passages). Lecture seule sur `runs/`, écriture dans `$CAGNN_ROOT/diagnostic/` seulement.
*Précautions de protocole.* (i) Les négatifs de test sont tirés au hasard : la valeur « orig » **ne reproduira pas** exactement celle du log (0,7976 pour A) ; on compare chaque variante à « orig » sur les **mêmes** négatifs, et la dispersion entre les 3 tirages donne le bruit d'évaluation. (ii) Le critère ±0,003 est le tien ; il faut le lire avec ce bruit mesuré.

| Résultat (variante − orig, mêmes négatifs) | Ce que ça voudrait dire |
|---|---|
| A et C : mélange et zéros dans ±0,003 | Le modèle **ignore** les entrées de gènes à l'évaluation : F ≈ A s'explique (rien à perdre), et ProtScape ne peut pas aider dans cette architecture telle qu'entraînée. |
| A chute, C chute autant | Le modèle utilise les entrées de gènes, mais **comme identifiants** : ce qu'on y met compte peu tant que les lignes sont distinctes. |
| C chute **plus** que A | Le modèle s'appuie sur le contenu ProtScape. |
| A ≈ orig, C chute | Peu probable ; signalerait que C a appris autre chose que A. |
*Limites.* Zéros et lignes mélangées sont hors distribution d'entraînement : une chute dit que le modèle dépend de ces entrées, pas qu'elles sont « bonnes ». Une absence de chute à l'évaluation ne prouve pas non plus qu'un modèle **entraîné** sans elles aurait la même note.

### 3) Contrôle positif (PROPOSÉ, NON IMPLÉMENTÉ)

Objectif : un bras où `inp` des gènes porte une information dont on sait qu'elle devrait changer la note, pour voir si le pipeline la transmet.

**H « SVD du graphe d'entraînement »** : `inp` des gènes = les 100 premiers vecteurs singuliers (échelle remise au Xavier) de la matrice d'adjacence gène × (médicaments ∪ maladies), construite
**uniquement** avec les arêtes `drug_protein` et `disease_protein` du **graphe d'entraînement** (`data.df_train`), jamais celles du test.
*Coût* : un run (≈ **1,25 GPU-h**, graine 1) plus une SVD creuse (27 610 × ≈ 25 000, quelques minutes de CPU, **non mesuré**). Fichiers à écrire : un bras `H` dans `arms.py` et une fonction pure testée, sur le modèle de F et G (non fait).
*Ce que ça prouverait.* Si H bat nettement A (au-delà de l'écart-type de 0,0074 entre graines) : le pipeline transmet et exploite des vecteurs de gènes informatifs ; F ≈ A et C ≈ A signifient alors que le contenu de ProtScape n'apporte rien de plus que le graphe ou n'est pas exploitable, pas qu'il y a un bug.
Si H ≈ A : **ambigu** : soit les vecteurs de gènes ne servent pas (cohérent avec 2), soit la SVD est redondante avec le graphe parce qu'elle en est tirée. Ce contrôle est donc concluant dans un sens seulement.

**H10 « ×10 »** : le même vecteur multiplié par 10 (soit `inp`×10 de A, de C ou de F). *Coût* : 1,25 GPU-h par run.
*Ce que ça prouverait* : que la note réagit à l'échelle de l'entrée. C'est un contrôle **faible** : la couche 1 est linéaire avec biais, les poids peuvent absorber l'échelle, et la trace (1) montre déjà que la sortie change (×2,9 et ×1,5 en norme relative) sans rien dire de la performance. À ne pas confondre avec un contrôle de *contenu*.

**Ma recommandation** : **(2) d'abord** (0,25 GPU-h, aucun réentraînement) ; si A et C restent dans le bruit, H ne servira qu'à confirmer, et le diagnostic ira vers l'hypothèse 1 (information déjà dans le graphe) ; sinon H (SVD) est le contrôle de contenu à lancer. Je ne propose pas de « contrôle oracle » qui injecterait les arêtes de test : les arêtes de test relient médicaments et maladies, pas des gènes, donc l'information ne passerait pas par `inp` des gènes et ce serait une fuite sans valeur diagnostique.

## Phase 2 : expériences proposées (non exécutées)

Coût de référence : un run de 500 époques coûte environ **1,25 GPU-heure** (A : 1 h 14 mesuré dans `reimport_5243225`), le coût de D n'est pas mesuré.
Commande de base (à exécuter sur demande), en modifiant `runner/arms.py` / `train.py` :
`sbatch --array=<i>%4 slurm/run_arm.sbatch` (`--gres=gpu:1`, `CAGNN_EXCLUDE_REV=1`).

**(a) Bras « constant »** : tous les gènes ont le **même** vecteur (même norme que le Xavier), donc pas d'identifiant. *Mesure* : combien le modèle dépend de l'identification aléatoire.
*Coût* : 1,25 GPU-h par graine. *Lecture* : si « constant » ≈ A (0,7976), les identifiants Xavier ne servent à rien et rien à injecter n'aidera : l'information vient de la structure du graphe (hypothèse 1). S'il est nettement plus bas, les identifiants comptent et B/C peuvent être limités par leur plus faible discriminabilité (hypothèse 2).
**(b) « ProtScape + hasard »** : `Xavier + α · ProtScape` normalisé (ou concaténation 50/50 si `n_inp` le permet). *Mesure* : ajouter la similarité sans perdre l'identification. *Coût* : 1,25 GPU-h par graine et par α (α ∈ {0,5 ; 1}). *Lecture* : si (b) > A, la similarité aide à condition de garder l'identification ; sinon ProtScape n'apporte rien de plus que le graphe.
**(c) « décorrélé »** (PCA whitening de `mean.npy`) : *Mesure* : retirer la corrélation (rang effectif → 100). *Coût* : 1,25 GPU-h par graine. *Lecture* : si C-whitened > C, l'hypothèse 2 est confirmée ; sinon écartée. *Risque* : le blanchiment amplifie les directions de faible variance (bruit).
**(d) Évaluation par strate** (A contre C sur les paires dont médicament ET maladie ont des voisins couverts, 68,8 % des arêtes). Les **prédictions par arête ne sont pas sauvegardées** : `finetune/` ne contient que `config.pkl`, `model.pt`, `node_embs.pt`. Elles sont **récupérables sans réentraîner** en rechargeant `model.pt` et `node_embs.pt`, mais cela exige un passage plein-graphe sur le test (non faisable avec 8 Go ni sans job). *Coût* : environ **0,2 GPU-h par modèle** (non mesuré) ; A, B, C seulement, car l'attention de D n'est pas dans `node_embs.pt` (le `state_dict` contient `injector.*`, que `load_pretrained` strict refuserait sans rebrancher l'attention). *Lecture* : si C > A sur les paires couvertes et < A ailleurs, l'effet existe mais est dilué ; si C ≈ A partout, hypothèse 1.

### Les deux que je retiens
1. **(a) « constant »**, parce qu'il départage les hypothèses 1 et 2 : c'est le seul test qui dit si le modèle utilise les features à autre chose qu'à identifier les nœuds. Le test 3 montre que la voie est dans les features ; (a) dit si le modèle en a besoin.
2. **(b) « ProtScape + hasard »**, parce qu'il isole la version favorable de l'idée : tout ce que ProtScape a de mieux que du Xavier (similarité) sans ce qu'il a de moins (corrélation, rang réduit). Si (b) ne bat pas A non plus, l'information est déjà dans le graphe.

(d) coûte peu et peut tourner en complément, mais il ne départage rien tant que la variance entre graines n'est pas connue. Je ne retiens pas (c) en premier : le test 2 montre une corrélation modérée, et (b) la contourne.

**À faire avant tout** (sans coût) : attendre la variance entre graines (graines 2 et 3), car sans elle les écarts de 0,0001 à 0,0009 ne se lisent pas.
