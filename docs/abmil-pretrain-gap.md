# Bras D (et E) : ce que devient l'attention pendant le pré-entraînement

Note du 2026-12-09. Les références §x renvoient à `00-contexte.md`. **Rien n'est tranché ici** : le risque
est décrit, les options sont listées sans recommandation. Rien de ceci n'a tourné sur le vrai `HeteroRGCN` :
le branchement est testé avec un faux modèle de même contrat d'appel (`tests/test_attach.py`).

## Ce qui se passe, dans l'ordre

1. **Avant le pré-entraînement.** `model_initialize` tire le Xavier (graine du run, identique au bras A).
   L'attention neuve (100 dim, 53 248 paramètres, `make_abmil`) est initialisée **dans un générateur isolé**,
   sans consommer le flux aléatoire global. Sa sortie est calculée **une fois, sans gradient**, et écrite dans
   `G.nodes['gene/protein'].data['inp']` pour les 14 782 gènes couverts ; les 12 828 autres gardent leur Xavier.
2. **Pendant le pré-entraînement** (2 époques, 10 280 pas). TxGNN lit les features par
   `blocks[0].srcdata['inp']` dans 4 processus fils (`num_workers=4`) : **aucun gradient ne remonte à
   l'attention** (§7.3). Ses poids restent **exactement ceux de l'initialisation aléatoire**, et les features
   injectées sont **constantes** pendant tout le pré-entraînement. L'attention n'est d'ailleurs pas encore
   branchée sur le modèle : le journal du pré-entraînement est identique à celui du bras A
   (`#param: 1015000`).
3. **À l'affinage.** `attach_trainable_attention` ajoute l'attention comme sous-module de `model.model`
   (donc dans l'AdamW de `TxGNN.finetune`, sans toucher à `TxGNN.py`) et un pré-hook recalcule `inp` avant chaque
   passage complet, avec gradient. Au **premier** passage, les features sont celles du pré-entraînement
   (mêmes poids, mêmes entrées) ; ensuite l'attention s'entraîne sur la perte médicament–maladie (lr 5e-4,
   ReduceLROnPlateau commun) et les features **changent à chaque époque**.

## Le risque : un décalage entre pré-entraînement et affinage

Le GNN est pré-entraîné sur les features `F0`, produites par une attention **aléatoire** ; il est ensuite
affiné sur des features `F_t` qui s'éloignent de `F0` à mesure que l'attention apprend. Or le
pré-entraînement vaut +0,0745 d'AUPRC (§3.4) : c'est le facteur le plus lourd que nous ayons mesuré. Si
`F_t` s'écarte beaucoup de `F0`, les poids pré-entraînés pourraient servir moins bien qu'au bras C, où les
features sont identiques de bout en bout.

- **Ce qui n'est pas mesuré** : l'ampleur de l'écart `‖F_t − F0‖ / ‖F0‖`. Il dépend de la vitesse à laquelle
  l'attention s'écarte de l'initialisation, que je ne connais pas. Je ne sais pas non plus si `F0` est proche
  de la moyenne simple (donc de C) : mes mesures sur l'ABMIL aléatoire (voir `abmil-options.md`) portent sur des
  instances gaussiennes, pas sur les vraies instances ProtScape projetées.
- **Conséquence pour l'interprétation** : le contraste D − C mélange (i) l'attention contre la moyenne, (ii) le
  fait que l'attention n'est entraînée qu'à l'affinage et (iii) le décalage ci-dessus. Le bras E (mêmes
  mécanismes sur sacs permutés) borne l'ensemble de ces effets d'attention **sans contenu biologique** ; c'est
  la comparaison D − E qui isole le contenu.

## Options (non tranchées)

| Option | Effet | Coût |
|---|---|---|
| Garder tel quel | D = attention entraînée à l'affinage seulement. | Aucun, mais le décalage reste non quantifié. |
| Mesurer le décalage | Consigner `‖F_t − F0‖ / ‖F0‖` à chaque validation : quantifie le risque avant d'interpréter D. | Quelques lignes dans `BagInjector` ; non fait. |
| Geler l'attention à l'affinage | Pas de décalage, mais D ≈ C si l'attention aléatoire est proche de l'uniforme (option (a) de `abmil-options.md`). | Perd l'adaptation à la tâche. |
| Entraîner aussi au pré-entraînement | Supprime le décalage. | Impossible sans modifier `TxGNN.py` : les features y sont lues dans des processus fils sans gradient. |

## Autres limites des bras D et E à connaître

- **Évaluation par maladie non prise en charge** (`--disease_eval` refusé pour D/E). `load_pretrained` recrée un
  modèle neuf puis charge `model.pt` en mode strict : les clés `injector.abmil.*` y sont de trop, et `inp` est
  relu depuis `node_embs.pt`. Les bras A à C n'ont pas ce problème, et le run `reimport` l'avait déjà désactivée.
- **Copie du meilleur modèle.** `finetune` conserve `best_model = copy.deepcopy(self.model)` et évalue le test
  dessus. Le pré-hook est une fonction de module (sans fermeture) pour que la copie utilise **sa propre**
  attention, celle de la meilleure validation. Test dédié, et il échoue bien avec une fermeture naïve.
- **Mémoire GPU, non mesurée.** L'attention parcourt toutes les instances à chaque passage complet, aussi à
  chaque validation (`evaluate_fb` n'est pas sous `no_grad`). Estimation grossière, pour ≈ 1,12 M d'instances si
  le fichier est en float32 : quelques tenseurs `(N, 256)` ≈ 1,15 Go chacun, plus un tenseur `(N, 8, 100)`
  ≈ 3,6 Go dans `abmil.py`, soit de l'ordre de 10 Go avec autograd. Les têtes ne diffèrent que par leurs poids
  (les valeurs sont les instances) : moyenner les 8 poids d'attention avant la somme est mathématiquement
  équivalent et supprime le tenseur `(N, 8, 100)`. Cela modifierait `abmil.py`, que tu m'as demandé de ne pas
  toucher ; je ne l'ai pas fait.
- **Weight decay.** L'AdamW de `finetune` applique son weight decay par défaut (0,01) à l'attention aussi.
- **Temps.** Non mesuré : d'où `--time=03:00:00` dans `slurm/run_arm.sbatch` au lieu de 02:30.
