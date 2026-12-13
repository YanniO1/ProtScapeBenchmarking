"""Metrique « par maladie » de l'article CellAwareGNN (section « Evaluation metrics »), fonctions pures (numpy).

DEFINITION (article) : pour chaque maladie de test ayant ``k`` indications de test, on prend ces ``k`` medicaments et
``k`` medicaments NEGATIFS tires au hasard ; on calcule l'AUPRC sur cette liste de ``2k`` elements ; on moyenne sur les
maladies. Relation ``indication`` seulement.

CE QUE L'ARTICLE NE PRECISE PAS, ET NOS CHOIX (a relire avec ``docs/paper-metric.md``)
--------------------------------------------------------------------------------------
* **Reservoir de negatifs** : tous les noeuds ``drug`` du graphe, moins les medicaments ayant une arete ``indication`` avec
  cette maladie dans le KG complet (train, valid ET test : l'union des decoupages est le KG entier, donc l'exclusion ne
  depend ni de la graine ni du decoupage). Les medicaments contre-indiques ou « off-label » pour la maladie restent
  eligibles (option ``also_exclude`` pour les retirer).
* **AUPRC** = precision moyenne a la ``average_precision_score`` de scikit-learn (somme sur les seuils distincts de
  ``(R_n - R_{n-1}) P_n``) ; les egalites de score sont traitees comme un seul seuil, comme scikit-learn.
* **Metriques de rang** (AP@K, Recall@K, MRR@10) : departage des egalites AU HASARD (generateur fixe) ; on compte aussi les
  listes ou un positif et un negatif ont exactement le meme score.
  ``AP@K = sum_{i<=K} P(i)*rel(i) / min(K, k)`` ; ``Recall@K = positifs dans le top K / k`` ;
  ``MRR@10 = 1/rang du premier positif`` s'il est dans les 10 premiers, sinon 0. ``K`` est plafonne a la taille de la liste
  (2k) : pour ``k = 1``, la liste a 2 elements et Recall@5 = 1 quoi qu'il arrive.
* **Negatifs tires une fois** : le generateur de chaque (tirage, maladie) est ``default_rng([graine, tirage, maladie])`` :
  il ne depend pas de l'ordre des maladies ni du modele, donc les MEMES negatifs servent a tous les modeles.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

KS = (5, 10)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Meme valeur que ``sklearn.metrics.average_precision_score`` (egalites groupees)."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], y[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1.0 - y)
    ends = np.r_[np.where(np.diff(s))[0], len(s) - 1]       # derniere position de chaque score distinct
    tp, fp = tps[ends], fps[ends]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    return float(np.sum((recall - np.r_[0.0, recall[:-1]]) * precision))


def list_metrics(scores: Sequence[float], labels: Sequence[int], rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """Toutes les metriques d'UNE liste (``k`` positifs + ``k`` negatifs)."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, k = len(y), int(y.sum())
    if k == 0:
        raise ValueError("liste sans positif")
    rng = rng if rng is not None else np.random.default_rng(0)
    # ordre decroissant, egalites departagees au hasard : cle secondaire aleatoire
    order = np.lexsort((rng.random(n), -scores))
    rel = y[order].astype(np.float64)
    cum = np.cumsum(rel)
    prec = cum / np.arange(1, n + 1)
    out = {"auprc": average_precision(scores, y)}
    for K in KS:
        Kc = min(K, n)
        out[f"ap{K}"] = float(np.sum(prec[:Kc] * rel[:Kc]) / min(K, k))
        out[f"recall{K}"] = float(cum[Kc - 1] / k)
    first = np.flatnonzero(rel)[0]
    out["mrr10"] = float(1.0 / (first + 1)) if first < 10 else 0.0
    pos, neg = scores[y == 1], scores[y == 0]
    out["tie_pos_neg"] = float(bool(np.isin(pos, neg).any()))
    return out


def random_ranking_metrics(labels: Sequence[int], rng: np.random.Generator, n_perm: int = 30) -> Dict[str, float]:
    """Moyenne (Monte-Carlo, ``n_perm`` ordres uniformes) des metriques d'un classement ALEATOIRE de cette liste."""
    acc: Dict[str, List[float]] = {}
    for _ in range(n_perm):
        m = list_metrics(rng.random(len(labels)), labels, rng)
        for key, v in m.items():
            acc.setdefault(key, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def sample_negatives(disease: int, k: int, draw: int, seed: int, candidates: np.ndarray) -> np.ndarray:
    """``k`` negatifs distincts parmi ``candidates`` (tableau trie). Deterministe en (graine, tirage, maladie)."""
    rng = np.random.default_rng([int(seed), int(draw), int(disease)])
    m = min(k, len(candidates))
    return np.sort(rng.choice(candidates, size=m, replace=False))


def build_lists(test_pos: Mapping[int, Iterable[int]], known: Mapping[int, set], drug_pool: np.ndarray,
                n_draws: int, seed: int, also_exclude: Optional[Mapping[int, set]] = None):
    """``{(draw, disease): (positifs, negatifs)}`` ; ``known`` = medicaments avec une indication CONNUE pour la maladie."""
    out = {}
    pool = np.asarray(drug_pool)
    for dis, pos in sorted(test_pos.items()):
        pos = np.unique(np.fromiter(pos, dtype=np.int64))
        banned = set(known.get(dis, ())) | set(pos.tolist()) | set((also_exclude or {}).get(dis, ()))
        cand = pool[~np.isin(pool, np.fromiter(banned, dtype=np.int64, count=len(banned)))]
        for d in range(n_draws):
            out[(d, dis)] = (pos, sample_negatives(dis, len(pos), d, seed, cand))
    return out


def summarize(rows: List[Dict[str, object]], keys: Sequence[str] = ("auprc", "ap5", "ap10", "recall5", "recall10", "mrr10")) -> Dict[str, float]:
    """Moyenne sur les maladies PUIS sur les tirages (ce que fait l'article pour une graine)."""
    by_draw: Dict[int, List[Dict[str, object]]] = {}
    for r in rows:
        by_draw.setdefault(int(r["draw"]), []).append(r)
    out = {}
    for key in keys:
        out[key] = float(np.mean([np.mean([float(r[key]) for r in rs]) for rs in by_draw.values()]))
    out["n_diseases"] = float(np.mean([len(rs) for rs in by_draw.values()]))
    return out


def k_stats(ks: Sequence[int]) -> Tuple[int, float, float]:
    """(nombre de maladies, moyenne de k, ecart-type de k, ddof=1)."""
    a = np.asarray(ks, dtype=np.float64)
    return len(a), float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


# --- Du modele aux lignes du CSV ------------------------------------------------------------------------------

PAIR_BASE = 1_000_000   # cle d'une paire (medicament, maladie) : maladie * PAIR_BASE + medicament (indices < 10^6)

ROW_FIELDS = ("arm", "seed", "direction", "draw", "disease", "k", "n_list",
              "auprc", "ap5", "ap10", "recall5", "recall10", "mrr10", "tie_pos_neg")


def pair_key(drug, disease):
    return np.asarray(disease, dtype=np.int64) * PAIR_BASE + np.asarray(drug, dtype=np.int64)


def unique_pairs(lists) -> np.ndarray:
    """Cles triees de TOUTES les paires a scorer (positifs et negatifs de tous les tirages)."""
    keys = [pair_key(pos, dis) for (_, dis), (pos, _) in lists.items()] + [pair_key(neg, dis) for (_, dis), (_, neg) in lists.items()]
    return np.unique(np.concatenate(keys))


def rows_from_scores(lists, keys: np.ndarray, scores: np.ndarray, arm: str, seed: int, direction: str,
                     tie_seed: int = 0) -> List[Dict[str, object]]:
    """Une ligne par (tirage, maladie). ``scores[i]`` est le score de la paire ``keys[i]`` (``keys`` triee)."""
    rows = []
    for (draw, dis), (pos, neg) in sorted(lists.items()):
        kp, kn = pair_key(pos, dis), pair_key(neg, dis)
        ip, in_ = np.searchsorted(keys, kp), np.searchsorted(keys, kn)
        last = len(keys) - 1
        if not (np.array_equal(keys[np.minimum(ip, last)], kp) and np.array_equal(keys[np.minimum(in_, last)], kn)):
            raise KeyError(f"paire absente des scores (maladie {dis})")
        s = np.concatenate([scores[ip], scores[in_]])
        y = np.concatenate([np.ones(len(ip), dtype=np.int64), np.zeros(len(in_), dtype=np.int64)])
        m = list_metrics(s, y, np.random.default_rng([tie_seed, draw, dis, 1]))
        rows.append({"arm": arm, "seed": seed, "direction": direction, "draw": draw, "disease": dis,
                     "k": len(pos), "n_list": len(y), **m})
    return rows


def random_rows(lists, n_perm: int = 30, tie_seed: int = 0) -> List[Dict[str, object]]:
    """Memes listes, classement ALEATOIRE (moyenne de ``n_perm`` ordres), pour situer les modeles."""
    rows = []
    for (draw, dis), (pos, neg) in sorted(lists.items()):
        y = np.r_[np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)]
        m = random_ranking_metrics(y, np.random.default_rng([tie_seed, draw, dis, 2]), n_perm)
        rows.append({"arm": "RANDOM", "seed": 0, "direction": "rand", "draw": draw, "disease": dis,
                     "k": len(pos), "n_list": len(y), **m})
    return rows
