# Limites connues

## Taille du graphe `gene/protein` : 27 610 nœuds, pas 27 671

Constat (2026-12-09, lecture de `kg1/node.csv` et `kg1/kg_directed.csv`) :

- `node.csv` liste 27 671 symboles `gene/protein`, mais seulement 27 610 `node_id` NCBI distincts.
- `preprocess_kg` numérote les identifiants uniques : le graphe a donc 27 610 nœuds (idx 0 à 27 609).
  61 symboles partagent un nœud avec un autre symbole. Aucun n'est dans ProtScape (14 782 appariés, 0 ambigu).
- Nœuds non couverts qui gardent leur Xavier : **27 610 − 14 782 = 12 828** (et non 12 889).

Conséquence sur l'échelle des features (décision de ne pas relancer `features/`) :

- `features/transform.json` a été calculé avec `n_nodes = 27671` : écart-type cible **0,0084863**.
- L'écart-type Xavier réel pour 27 610 nœuds est `sqrt(2/(100+27610))` = **0,0084955**.
- Les features injectées sont donc plus petites d'environ **0,11 %** que l'échelle Xavier réelle.
  Cet écart est jugé négligeable ; il est connu, non corrigé, et vaut pour B, C et D (même repère).

Le chiffre « 0,008486 » de `docs/00-contexte.md` correspond à 27 671 nœuds ; ce fichier n'est pas modifié.
