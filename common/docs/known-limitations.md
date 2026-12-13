# Known limitations

## Size of the `gene/protein` graph: 27,610 nodes, not 27,671

Finding (2026-12-09, from reading `kg1/node.csv` and `kg1/kg_directed.csv`):

- `node.csv` lists 27,671 `gene/protein` symbols, but only 27,610 distinct NCBI `node_id`s.
- `preprocess_kg` numbers the unique identifiers, so the graph has 27,610 nodes (idx 0 to 27,609).
  61 symbols share a node with another symbol. None of them is in ProtScape (14,782 matched, 0 ambiguous).
- Uncovered nodes that keep their Xavier vector: **27,610 − 14,782 = 12,828** (and not 12,889).

Consequence for the feature scale (decision not to rebuild `features/`):

- `features/transform.json` was computed with `n_nodes = 27671`: target standard deviation **0.0084863**.
- The actual Xavier standard deviation for 27,610 nodes is `sqrt(2/(100+27610))` = **0.0084955**.
- The injected features are therefore about **0.11 %** smaller than the real Xavier scale.
  This gap is considered negligible; it is known, not corrected, and applies to B, C and D (same reference).

The figure "0.008486" in `docs/00-contexte.md` (a working note that is not in this repository) corresponds to 27,671 nodes; that file is not modified.
