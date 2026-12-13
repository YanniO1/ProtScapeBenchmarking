"""Etiquettes (medicament, maladie) et sacs de cibles, depuis le KG COMPLET (``kg1/kg.csv``).

POURQUOI LE KG COMPLET ET NON UN DECOUPAGE TxGNN
------------------------------------------------
La question posee n'est pas celle de CellAwareGNN (pas de graphe, pas de decoupage maladie-par-maladie) : on
etiquette positif tout medicament qui a une arete ``indication`` vers la maladie dans ``kg.csv`` entier, et on
fait sa propre validation croisee (``folds.py``).

POURQUOI LES CANDIDATS SONT « MEDICAMENTS AVEC >= 1 CIBLE COUVERTE »
---------------------------------------------------------------------
Un medicament sans cible couverte par ProtScape a un sac VIDE : aucune variante a base d'embeddings ne peut le
scorer, et le garder avec un score arbitraire fausserait la comparaison. Il est ecarte (et compte), pour TOUTES
les variantes, y compris la base de popularite, afin que les cinq variantes soient evaluees sur les memes medicaments.
La definition de « candidat » ne depend pas de la maladie.

POURQUOI LA CLE D'UN GENE EST SON ``node_index`` DE ``node.csv``
-----------------------------------------------------------------
``kg.csv`` designe les noeuds par ce meme numero. L'appariement avec les symboles ProtScape reutilise
``injection.match`` (symbole en MAJUSCULES des deux cotes) : un symbole ambigu n'est pas apparie. Ici il n'y a pas de
graphe TxGNN, donc pas de fusion d'identifiants NCBI par ``preprocess_kg`` : un gene = une ligne de ``node.csv``.

LE NOEUD « Parkinson » DE PrimeKG
----------------------------------
PrimeKG regroupe des maladies MONDO en un noeud (``node_id`` du type ``11764_..._5180_..._13167``, source
``MONDO_grouped``) : MONDO:0005180 est le composant ``5180``. ``find_disease`` cherche ce composant et REFUSE
de choisir s'il y a zero ou plusieurs noeuds.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

KG_RELATIONS = ("indication", "drug_protein")


@dataclass
class KGTables:
    ind: np.ndarray            # (n, 2) paires UNIQUES (drug, disease) ; node_index
    dt: np.ndarray             # (n, 2) paires UNIQUES (drug, gene)
    names: Dict[int, str]      # node_index -> nom (medicament, maladie, symbole de gene)
    other: np.ndarray          # (n, 2) paires (drug, disease) contraindication ou off-label (info seulement)


def read_kg(kg_dir: str) -> KGTables:
    """Lit ``kg.csv`` par blocs (1 Go) en ne gardant que les relations utiles.

    Pourquoi dedoubler : ``kg.csv`` stocke chaque arete dans les DEUX sens ; on oriente (drug, disease) et
    (drug, gene) puis on deduplique, sinon chaque positif compterait deux fois.
    """
    import pandas as pd
    keep = ("indication", "drug_protein", "contraindication", "off-label use")
    parts = []
    for c in pd.read_csv(os.path.join(kg_dir, "kg.csv"), dtype=str, chunksize=500_000,
                         usecols=["relation", "x_index", "x_type", "x_name", "y_index", "y_type", "y_name"]):
        parts.append(c[c.relation.isin(keep)])
    kg = pd.concat(parts, ignore_index=True)
    drug_first = kg.x_type == "drug"
    drug = np.where(drug_first, kg.x_index, kg.y_index).astype(np.int64)
    other_ix = np.where(drug_first, kg.y_index, kg.x_index).astype(np.int64)
    names: Dict[int, str] = {}
    for idx, nm in zip(np.r_[kg.x_index.astype(np.int64), kg.y_index.astype(np.int64)], np.r_[kg.x_name, kg.y_name]):
        names[int(idx)] = nm
    rel = kg.relation.to_numpy()

    def pairs(mask):
        p = np.stack([drug[mask], other_ix[mask]], axis=1)
        return np.unique(p, axis=0)

    return KGTables(pairs(rel == "indication"), pairs(rel == "drug_protein"), names,
                    pairs(np.isin(rel, ("contraindication", "off-label use"))))


def find_disease(nodes, mondo: str = "0005180") -> int:
    """``node_index`` du noeud maladie dont le ``node_id`` contient le composant MONDO ``mondo``."""
    comp = str(int(mondo))
    sub = nodes[nodes.node_type == "disease"]
    hit = sub[sub.node_id.str.split("_").map(lambda t: comp in t)]
    if len(hit) != 1:
        raise ValueError(f"MONDO:{mondo} : {len(hit)} noeuds maladie trouves (1 attendu) : {hit.node_name.tolist()}")
    return int(hit.node_index.iloc[0])


@dataclass
class DrugTable:
    """Medicaments candidats (au moins une cible couverte), triés par ``node_index``."""

    drugs: np.ndarray                 # (n,) node_index
    targets: List[np.ndarray]         # par medicament : cles de genes COUVERTS, triees
    n_targets_all: np.ndarray         # (n,) nombre de cibles du KG, couvertes ou non
    n_ind_total: np.ndarray           # (n,) nombre de maladies distinctes pour lesquelles il est indique
    n_dropped: int                    # medicaments du KG sans aucune cible couverte
    n_drugs_with_targets: int         # medicaments ayant >= 1 cible dans le KG

    def __len__(self):
        return len(self.drugs)


def build_drug_table(kg: KGTables, covered: Sequence[int]) -> DrugTable:
    cov = set(int(g) for g in covered)
    by: Dict[int, List[int]] = defaultdict(list)
    for d, g in kg.dt:
        by[int(d)].append(int(g))
    drugs, targets, nall = [], [], []
    for d in sorted(by):
        t = sorted(g for g in set(by[d]) if g in cov)
        if t:
            drugs.append(d)
            targets.append(np.asarray(t, dtype=np.int64))
            nall.append(len(set(by[d])))
    drugs = np.asarray(drugs, dtype=np.int64)
    cnt = defaultdict(int)
    for d, _ in kg.ind:
        cnt[int(d)] += 1
    n_ind = np.asarray([cnt.get(int(d), 0) for d in drugs], dtype=np.int64)
    return DrugTable(drugs, targets, np.asarray(nall, dtype=np.int64), n_ind, len(by) - len(drugs), len(by))


def disease_labels(kg: KGTables, table: DrugTable, disease: int) -> np.ndarray:
    """``y[i] = 1`` si le medicament ``i`` a une arete ``indication`` vers ``disease`` (KG complet)."""
    pos = set(int(d) for d, s in kg.ind if int(s) == int(disease))
    return np.asarray([int(d) in pos for d in table.drugs], dtype=np.int64)


def n_ind_other(kg: KGTables, table: DrugTable, disease: int) -> np.ndarray:
    """Nombre de maladies INDIQUEES, la maladie visee exclue : pas de fuite de ses etiquettes (base de popularite)."""
    y = disease_labels(kg, table, disease)
    return table.n_ind_total - y


def positives_per_disease(kg: KGTables, table: DrugTable) -> Dict[int, int]:
    """Nombre de medicaments CANDIDATS positifs, par maladie."""
    cand = set(int(d) for d in table.drugs)
    cnt: Dict[int, int] = defaultdict(int)
    for d, s in kg.ind:
        if int(d) in cand:
            cnt[int(s)] += 1
    return dict(cnt)


def pick_secondary(counts: Dict[int, int], exclude: int, n: int = 5) -> List[Tuple[int, int]]:
    """Les ``n`` maladies ayant le plus de positifs candidats, hors ``exclude`` ; egalites -> plus petit ``node_index``.

    Pourquoi un critere de COMPTE seul, fige avant tout resultat : choisir les maladies « ou ca marche » serait
    un biais de selection.
    """
    items = [(d, c) for d, c in counts.items() if d != int(exclude)]
    items.sort(key=lambda t: (-t[1], t[0]))
    return items[:n]
