"""Per-disease metric of the CellAwareGNN article ("Evaluation metrics" section), pure functions (numpy).

DEFINITION (article): for each test disease with ``k`` test indications, take those ``k`` drugs and ``k`` NEGATIVE
drugs drawn at random; compute the AUPRC on this list of ``2k`` items; average over the diseases.
``indication`` relation only.

WHAT THE ARTICLE DOES NOT SPECIFY, AND OUR CHOICES (to read with ``docs/paper-metric.md``)
-------------------------------------------------------------------------------------------
* **Negative pool**: all ``drug`` nodes of the graph, minus the drugs with an ``indication`` edge with that disease
  in the full KG (train, valid AND test: the union of the splits is the whole KG, so the exclusion depends on
  neither the seed nor the split). Drugs contraindicated or "off-label" for the disease stay
  eligible (option ``also_exclude`` to remove them).
* **AUPRC** = average precision as in scikit-learn's ``average_precision_score`` (sum over the distinct thresholds of
  ``(R_n - R_{n-1}) P_n``); tied scores are treated as a single threshold, like scikit-learn.
* **Rank metrics** (AP@K, Recall@K, MRR@10): ties broken AT RANDOM (fixed generator); the lists where a positive
  and a negative have exactly the same score are also counted.
  ``AP@K = sum_{i<=K} P(i)*rel(i) / min(K, k)``; ``Recall@K = positives in the top K / k``;
  ``MRR@10 = 1/rank of the first positive`` if it is in the first 10, else 0. ``K`` is capped at the list size
  (2k): for ``k = 1`` the list has 2 items and Recall@5 = 1 whatever happens.
* **Negatives drawn once**: the generator of each (draw, disease) is ``default_rng([seed, draw, disease])``:
  it depends neither on the disease order nor on the model, so the SAME negatives serve all models.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

KS = (5, 10)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Same value as ``sklearn.metrics.average_precision_score`` (ties grouped)."""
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
    """All the metrics of ONE list (``k`` positives + ``k`` negatives)."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, k = len(y), int(y.sum())
    if k == 0:
        raise ValueError("list with no positive")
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
    """Mean (Monte Carlo, ``n_perm`` uniform orderings) of the metrics of a RANDOM ranking of this list."""
    acc: Dict[str, List[float]] = {}
    for _ in range(n_perm):
        m = list_metrics(rng.random(len(labels)), labels, rng)
        for key, v in m.items():
            acc.setdefault(key, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def sample_negatives(disease: int, k: int, draw: int, seed: int, candidates: np.ndarray) -> np.ndarray:
    """``k`` distinct negatives among ``candidates`` (sorted array). Deterministic in (seed, draw, disease)."""
    rng = np.random.default_rng([int(seed), int(draw), int(disease)])
    m = min(k, len(candidates))
    return np.sort(rng.choice(candidates, size=m, replace=False))


def build_lists(test_pos: Mapping[int, Iterable[int]], known: Mapping[int, set], drug_pool: np.ndarray,
                n_draws: int, seed: int, also_exclude: Optional[Mapping[int, set]] = None):
    """``{(draw, disease): (positives, negatives)}``; ``known`` = drugs with a KNOWN indication for the disease."""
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
    """Mean over the diseases THEN over the draws (what the article does for one seed)."""
    by_draw: Dict[int, List[Dict[str, object]]] = {}
    for r in rows:
        by_draw.setdefault(int(r["draw"]), []).append(r)
    out = {}
    for key in keys:
        out[key] = float(np.mean([np.mean([float(r[key]) for r in rs]) for rs in by_draw.values()]))
    out["n_diseases"] = float(np.mean([len(rs) for rs in by_draw.values()]))
    return out


def k_stats(ks: Sequence[int]) -> Tuple[int, float, float]:
    """(number of diseases, mean of k, standard deviation of k, ddof=1)."""
    a = np.asarray(ks, dtype=np.float64)
    return len(a), float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


# --- From the model to the CSV rows ---------------------------------------------------------------------------

PAIR_BASE = 1_000_000   # key of a (drug, disease) pair: disease * PAIR_BASE + drug (indices < 10^6)

ROW_FIELDS = ("arm", "seed", "direction", "draw", "disease", "k", "n_list",
              "auprc", "ap5", "ap10", "recall5", "recall10", "mrr10", "tie_pos_neg")


def pair_key(drug, disease):
    return np.asarray(disease, dtype=np.int64) * PAIR_BASE + np.asarray(drug, dtype=np.int64)


def unique_pairs(lists) -> np.ndarray:
    """Sorted keys of ALL pairs to score (positives and negatives of all draws)."""
    keys = [pair_key(pos, dis) for (_, dis), (pos, _) in lists.items()] + [pair_key(neg, dis) for (_, dis), (_, neg) in lists.items()]
    return np.unique(np.concatenate(keys))


def rows_from_scores(lists, keys: np.ndarray, scores: np.ndarray, arm: str, seed: int, direction: str,
                     tie_seed: int = 0) -> List[Dict[str, object]]:
    """One row per (draw, disease). ``scores[i]`` is the score of pair ``keys[i]`` (``keys`` sorted)."""
    rows = []
    for (draw, dis), (pos, neg) in sorted(lists.items()):
        kp, kn = pair_key(pos, dis), pair_key(neg, dis)
        ip, in_ = np.searchsorted(keys, kp), np.searchsorted(keys, kn)
        last = len(keys) - 1
        if not (np.array_equal(keys[np.minimum(ip, last)], kp) and np.array_equal(keys[np.minimum(in_, last)], kn)):
            raise KeyError(f"pair missing from the scores (disease {dis})")
        s = np.concatenate([scores[ip], scores[in_]])
        y = np.concatenate([np.ones(len(ip), dtype=np.int64), np.zeros(len(in_), dtype=np.int64)])
        m = list_metrics(s, y, np.random.default_rng([tie_seed, draw, dis, 1]))
        rows.append({"arm": arm, "seed": seed, "direction": direction, "draw": draw, "disease": dis,
                     "k": len(pos), "n_list": len(y), **m})
    return rows


def random_rows(lists, n_perm: int = 30, tie_seed: int = 0) -> List[Dict[str, object]]:
    """Same lists, RANDOM ranking (mean of ``n_perm`` orderings), to place the models."""
    rows = []
    for (draw, dis), (pos, neg) in sorted(lists.items()):
        y = np.r_[np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)]
        m = random_ranking_metrics(y, np.random.default_rng([tie_seed, draw, dis, 2]), n_perm)
        rows.append({"arm": "RANDOM", "seed": 0, "direction": "rand", "draw": draw, "disease": dis,
                     "k": len(pos), "n_list": len(y), **m})
    return rows
