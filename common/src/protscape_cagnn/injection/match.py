"""Matching ProtScape genes and PrimeKG's ``gene/protein`` nodes, by symbol.

RULE (docs/00-contexte.md §2.3, ``TxGNN/legacy/local/coverage.py``): the join is
made on the gene SYMBOL, in UPPERCASE on both sides. Expected result: all
14,782 ProtScape genes find a PrimeKG node. The graph has 27,610
``gene/protein`` nodes (not 27,671: 61 symbols share an NCBI identifier
with another one and ``preprocess_kg`` merges them): the other 12,828 nodes keep their Xavier.

WHERE THE NAMES AND INDICES REALLY ARE (checked in the real code, TxData.py / utils.py)
-----------------------------------------------------------------------------------------
* ``model.df`` (= ``kg_directed.csv``) only has ``x_type, x_id, relation, y_type, y_id, x_idx,
  y_idx``: NO name. ``preprocess_kg`` restricts it to these columns then, per node type,
  numbers the UNIQUE ``x_id``/``y_id`` (sorted): ``x_idx`` = rank of the identifier within its type.
  ``x_id`` is text like ``"9796.0"`` (``convert2str`` turns it into a float).
* The names are in ``node.csv`` of the data folder, TAB-SEPARATED: ``node_index,
  node_id, node_type, node_name, node_source``; for ``gene/protein``, ``node_id`` is the NCBI
  identifier (``"9796"``) and ``node_name`` the SYMBOL (``"PHYHIP"``). ``kg.csv`` carries the same names
  (``x_name``/``y_name``) but weighs ~1 GB.
* The join is therefore: symbol --(node.csv)--> ``node_id`` --(model.df, after removing the ``.0``)-->
  ``idx``. The identifiers are normalised to text on BOTH sides.
* WARNING: ``node_id`` is not injective in ``node.csv`` (several ``gene/protein`` nodes
  share the same NCBI identifier). ``preprocess_kg`` MERGES them into a single ``idx``: two
  symbols can therefore denote the same node of the graph. This is detected and reported (``shared_node``).

WHAT THE MODULE REFUSES TO GUESS
--------------------------------
A symbol that denotes several PrimeKG nodes, or two ProtScape symbols that
collapse onto the same key after uppercasing, is AMBIGUOUS: it is not
matched and it is FLAGGED. Placing a vector on the wrong node is worse than
placing none. The report also lists the ProtScape symbols with no node:
nothing is silently ignored.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

import os

import numpy as np

NTYPE = "gene/protein"


@dataclass
class MatchReport:
    n_protscape: int = 0
    n_prime_nodes: int = 0                 # noeuds du graphe (idx distincts) portant un symbole
    n_matched: int = 0
    unmatched: List[str] = field(default_factory=list)            # symbole ProtScape sans noeud PrimeKG
    ambiguous_protscape: List[str] = field(default_factory=list)  # deux symboles -> meme cle majuscule
    ambiguous_prime: Dict[str, List[int]] = field(default_factory=dict)  # un symbole -> plusieurs noeuds
    shared_node: Dict[int, List[str]] = field(default_factory=dict)      # un noeud <- plusieurs symboles ProtScape

    def summary(self) -> str:
        return (f"[match] ProtScape {self.n_protscape} | noeuds PrimeKG {self.n_prime_nodes} | apparies {self.n_matched} | "
                f"sans noeud {len(self.unmatched)} | ambigus cote ProtScape {len(self.ambiguous_protscape)} | "
                f"ambigus cote PrimeKG {len(self.ambiguous_prime)} | noeud partage {len(self.shared_node)}")


def load_node_table(data_folder: str):
    """``node.csv`` of the data folder (tabs, everything as text).

    Why ``dtype=str``: ``node_id`` must stay a text comparable to ``x_id`` after
    normalisation; ``"9796"`` read as an integer would not be confused with ``"9796.0"`` without
    this step, and identifiers like ``DB00001`` are not numeric.
    """
    import pandas as pd
    return pd.read_csv(os.path.join(data_folder, "node.csv"), sep="\t", dtype=str,
                       usecols=["node_id", "node_type", "node_name"])


def normalize_ids(series):
    """Identifiers as text, without a trailing ``.0``: ``"9796.0"`` and ``"9796"`` become ``"9796"``."""
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def build_prime_index(df, nodes, ntype: str = NTYPE) -> Dict[str, List[int]]:
    """``UPPERCASE_SYMBOL -> [graph node indices]``.

    ``df``: ``model.df`` (columns ``x_type, x_id, y_type, y_id, x_idx, y_idx``).
    ``nodes``: ``load_node_table(...)`` (columns ``node_id, node_type, node_name``).
    A node of ``node.csv`` absent from ``df`` (isolated, dropped by preprocessing) has no
    ``idx``: it is ignored, it does not exist in the graph.
    """
    id2idx: Dict[str, int] = {}
    for side in ("x", "y"):
        sub = df.loc[df[f"{side}_type"] == ntype, [f"{side}_id", f"{side}_idx"]].drop_duplicates()
        for nid, idx in zip(normalize_ids(sub[f"{side}_id"]), sub[f"{side}_idx"]):
            idx = int(float(idx))  # the CSV stores the idx as floats ("27422.0")
            if id2idx.setdefault(nid, idx) != idx:  # one identifier, two numbers: the graph would be inconsistent
                raise ValueError(f"identifiant {nid!r} associe a deux idx ({id2idx[nid]} et {idx})")
    nd = nodes.loc[nodes["node_type"] == ntype, ["node_id", "node_name"]].copy()
    nd["node_id"] = normalize_ids(nd["node_id"])
    out: Dict[str, set] = defaultdict(set)
    for nid, name in zip(nd["node_id"], nd["node_name"]):
        if isinstance(name, str) and nid in id2idx:
            out[name.upper()].add(id2idx[nid])
    return {k: sorted(v) for k, v in out.items()}


def match_symbols(protscape_genes: Sequence[str], prime_index: Mapping[str, Sequence[int]]
                  ) -> Tuple[np.ndarray, np.ndarray, MatchReport]:
    """Returns ``(feature_rows, node_rows, report)``.

    ``feature_rows[j]`` is the index of the gene in the ProtScape features;
    ``node_rows[j]`` the corresponding PrimeKG node; ``j`` follows the order of
    the features. Only the unambiguous matches appear there.
    """
    rep = MatchReport(n_protscape=len(protscape_genes),
                      n_prime_nodes=len({i for v in prime_index.values() for i in v}))
    keys = [g.upper() for g in protscape_genes]
    count: Dict[str, int] = defaultdict(int)
    for k in keys:
        count[k] += 1
    frows, nrows = [], []
    for i, (g, k) in enumerate(zip(protscape_genes, keys)):
        if count[k] > 1:
            rep.ambiguous_protscape.append(g)
            continue
        nodes = prime_index.get(k)
        if not nodes:
            rep.unmatched.append(g)
        elif len(nodes) > 1:
            rep.ambiguous_prime[g] = list(nodes)
        else:
            frows.append(i)
            nrows.append(int(nodes[0]))
    # Two ProtScape symbols on the SAME node (shared NCBI identifier, merged by preprocess_kg):
    # one would overwrite the other. Neither is kept, and they are reported.
    by_node: Dict[int, List[int]] = defaultdict(list)
    for j, n in enumerate(nrows):
        by_node[n].append(j)
    drop = set()
    for n, js in by_node.items():
        if len(js) > 1:
            rep.shared_node[int(n)] = [protscape_genes[frows[j]] for j in js]
            drop.update(js)
    keep = [j for j in range(len(frows)) if j not in drop]
    frows = [frows[j] for j in keep]
    nrows = [nrows[j] for j in keep]
    rep.n_matched = len(frows)
    return np.asarray(frows, dtype=np.int64), np.asarray(nrows, dtype=np.int64), rep
