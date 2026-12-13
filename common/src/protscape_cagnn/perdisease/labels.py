"""(Drug, disease) labels and target bags, from the FULL KG (``kg1/kg.csv``).

WHY THE FULL KG AND NOT A TxGNN SPLIT
---------------------------------------
The question asked is not CellAwareGNN's (no graph, no disease-by-disease split): any drug with an
``indication`` edge to the disease in the full ``kg.csv`` is labelled positive, and
the cross-validation (``folds.py``) is its own.

WHY THE CANDIDATES ARE "DRUGS WITH >= 1 COVERED TARGET"
----------------------------------------------------------
A drug with no target covered by ProtScape has an EMPTY bag: no embedding-based variant can
score it, and keeping it with an arbitrary score would bias the comparison. It is dropped (and counted), for ALL
variants, including the popularity baseline, so that the five variants are evaluated on the same drugs.
The definition of "candidate" does not depend on the disease.

WHY A GENE'S KEY IS ITS ``node_index`` FROM ``node.csv``
------------------------------------------------------------
``kg.csv`` refers to nodes by this same number. The matching with the ProtScape symbols reuses
``injection.match`` (symbol in UPPERCASE on both sides): an ambiguous symbol is not matched. Here there is no
TxGNN graph, hence no merging of NCBI identifiers by ``preprocess_kg``: one gene = one row of ``node.csv``.

PrimeKG's "Parkinson" NODE
---------------------------
PrimeKG groups MONDO diseases into one node (``node_id`` of the form ``11764_..._5180_..._13167``, source
``MONDO_grouped``): MONDO:0005180 is the component ``5180``. ``find_disease`` looks for this component and REFUSES
to choose if there are zero or several nodes.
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
    """Reads ``kg.csv`` in chunks (1 GB), keeping only the relations needed.

    Why dedupe: ``kg.csv`` stores every edge in BOTH directions; (drug, disease) and
    (drug, gene) are oriented then deduplicated, otherwise every positive would count twice.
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
    """``node_index`` of the disease node whose ``node_id`` contains the MONDO component ``mondo``."""
    comp = str(int(mondo))
    sub = nodes[nodes.node_type == "disease"]
    hit = sub[sub.node_id.str.split("_").map(lambda t: comp in t)]
    if len(hit) != 1:
        raise ValueError(f"MONDO:{mondo} : {len(hit)} noeuds maladie trouves (1 attendu) : {hit.node_name.tolist()}")
    return int(hit.node_index.iloc[0])


@dataclass
class DrugTable:
    """Candidate drugs (at least one covered target), sorted by ``node_index``."""

    drugs: np.ndarray                 # (n,) node_index
    targets: List[np.ndarray]         # per drug: COVERED gene keys, sorted
    n_targets_all: np.ndarray         # (n,) number of KG targets, covered or not
    n_ind_total: np.ndarray           # (n,) number of distinct diseases it is indicated for
    n_dropped: int                    # KG drugs with no covered target at all
    n_drugs_with_targets: int         # drugs with >= 1 target in the KG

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
    """``y[i] = 1`` if drug ``i`` has an ``indication`` edge to ``disease`` (full KG)."""
    pos = set(int(d) for d, s in kg.ind if int(s) == int(disease))
    return np.asarray([int(d) in pos for d in table.drugs], dtype=np.int64)


def n_ind_other(kg: KGTables, table: DrugTable, disease: int) -> np.ndarray:
    """Number of INDICATED diseases, the target disease excluded: no leakage of its labels (popularity baseline)."""
    y = disease_labels(kg, table, disease)
    return table.n_ind_total - y


def positives_per_disease(kg: KGTables, table: DrugTable) -> Dict[int, int]:
    """Number of positive CANDIDATE drugs, per disease."""
    cand = set(int(d) for d in table.drugs)
    cnt: Dict[int, int] = defaultdict(int)
    for d, s in kg.ind:
        if int(d) in cand:
            cnt[int(s)] += 1
    return dict(cnt)


def pick_secondary(counts: Dict[int, int], exclude: int, n: int = 5) -> List[Tuple[int, int]]:
    """The ``n`` diseases with the most candidate positives, excluding ``exclude``; ties -> smallest ``node_index``.

    Why a COUNT-only criterion, fixed before any result: choosing the diseases "where it works" would be
    a selection bias.
    """
    items = [(d, c) for d, c in counts.items() if d != int(exclude)]
    items.sort(key=lambda t: (-t[1], t[0]))
    return items[:n]
