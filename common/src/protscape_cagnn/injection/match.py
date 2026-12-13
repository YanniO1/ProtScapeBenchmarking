"""Appariement des genes ProtScape et des noeuds ``gene/protein`` de PrimeKG, par symbole.

REGLE (docs/00-contexte.md §2.3, ``TxGNN/legacy/local/coverage.py``) : la jointure se
fait sur le SYMBOLE de gene, en MAJUSCULES des deux cotes. Resultat attendu : les
14 782 genes ProtScape trouvent tous un noeud PrimeKG. Le graphe compte 27 610
noeuds ``gene/protein`` (et non 27 671 : 61 symboles partagent un identifiant NCBI
avec un autre et ``preprocess_kg`` les fusionne) : les 12 828 autres noeuds gardent leur Xavier.

OU SONT REELLEMENT LES NOMS ET LES INDICES (verifie dans le vrai code, TxData.py / utils.py)
--------------------------------------------------------------------------------------------
* ``model.df`` (= ``kg_directed.csv``) n'a que ``x_type, x_id, relation, y_type, y_id, x_idx,
  y_idx`` : PAS de nom. ``preprocess_kg`` le restreint a ces colonnes puis, par type de noeud,
  numerote les ``x_id``/``y_id`` UNIQUES (tri) : ``x_idx`` = rang de l'identifiant dans son type.
  ``x_id`` est un texte comme ``"9796.0"`` (``convert2str`` le passe en flottant).
* Les noms sont dans ``node.csv`` du dossier de donnees, SEPARE PAR TABULATIONS : ``node_index,
  node_id, node_type, node_name, node_source`` ; pour ``gene/protein``, ``node_id`` est l'identifiant
  NCBI (``"9796"``) et ``node_name`` le SYMBOLE (``"PHYHIP"``). ``kg.csv`` porte les memes noms
  (``x_name``/``y_name``) mais pese ~1 Go.
* La jointure est donc : symbole --(node.csv)--> ``node_id`` --(model.df, apres retrait du ``.0``)-->
  ``idx``. Les identifiants sont normalises en texte des DEUX cotes.
* ATTENTION : ``node_id`` n'est pas injectif dans ``node.csv`` (plusieurs noeuds ``gene/protein``
  partagent un meme identifiant NCBI). ``preprocess_kg`` les FUSIONNE en un seul ``idx`` : deux
  symboles peuvent donc designer le meme noeud du graphe. C'est detecte et rapporte (``shared_node``).

CE QUE LE MODULE REFUSE DE DEVINER
----------------------------------
Un symbole qui designe plusieurs noeuds PrimeKG, ou deux symboles ProtScape qui
tombent sur la meme cle apres passage en majuscules, est AMBIGU : il n'est pas
apparie et il est SIGNALE. Mettre un vecteur sur le mauvais noeud est pire que
n'en mettre aucun. Le rapport liste aussi les symboles ProtScape sans noeud :
rien n'est ignore en silence.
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
    """``node.csv`` du dossier de donnees (tabulations, tout en texte).

    Pourquoi ``dtype=str`` : ``node_id`` doit rester un texte comparable a ``x_id`` apres
    normalisation ; ``"9796"`` lu en entier ne se confondrait pas avec ``"9796.0"`` sans
    cette etape, et des identifiants comme ``DB00001`` ne sont pas numeriques.
    """
    import pandas as pd
    return pd.read_csv(os.path.join(data_folder, "node.csv"), sep="\t", dtype=str,
                       usecols=["node_id", "node_type", "node_name"])


def normalize_ids(series):
    """Identifiants en texte, sans ``.0`` final : ``"9796.0"`` et ``"9796"`` deviennent ``"9796"``."""
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def build_prime_index(df, nodes, ntype: str = NTYPE) -> Dict[str, List[int]]:
    """``SYMBOLE_MAJUSCULE -> [indices de noeud du graphe]``.

    ``df`` : ``model.df`` (colonnes ``x_type, x_id, y_type, y_id, x_idx, y_idx``).
    ``nodes`` : ``load_node_table(...)`` (colonnes ``node_id, node_type, node_name``).
    Un noeud de ``node.csv`` absent de ``df`` (isole, ecarte par le pretraitement) n'a pas
    d'``idx`` : il est ignore, il n'existe pas dans le graphe.
    """
    id2idx: Dict[str, int] = {}
    for side in ("x", "y"):
        sub = df.loc[df[f"{side}_type"] == ntype, [f"{side}_id", f"{side}_idx"]].drop_duplicates()
        for nid, idx in zip(normalize_ids(sub[f"{side}_id"]), sub[f"{side}_idx"]):
            idx = int(float(idx))  # le CSV stocke les idx en flottants ("27422.0")
            if id2idx.setdefault(nid, idx) != idx:  # un identifiant, deux numeros : le graphe serait incoherent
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
    """Renvoie ``(feature_rows, node_rows, rapport)``.

    ``feature_rows[j]`` est l'indice du gene dans les features ProtScape ;
    ``node_rows[j]`` le noeud PrimeKG correspondant ; ``j`` suit l'ordre des
    features. Seuls les appariements non ambigus y figurent.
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
    # Deux symboles ProtScape sur le MEME noeud (identifiant NCBI partage, fusionne par preprocess_kg) :
    # l'un ecraserait l'autre. On n'en garde aucun, et on les rapporte.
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
