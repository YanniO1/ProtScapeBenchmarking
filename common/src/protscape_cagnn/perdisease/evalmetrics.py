"""Per-fold metrics: balanced list (PRIMARY), full pool (secondary), and bootstrap over the positive drugs.

BALANCED LIST (PRIMARY)
------------------------
All the positives of the test fold + as many negatives of the test fold drawn at random, 10 draws, mean of the AUPRCs.
Chance level: 0.5 in the limit, but higher for few positives (``balanced_chance``: ~0.6 for k=5), printed alongside. The draws depend ONLY on ``(negative seed, cross-validation seed, fold, draw)``: they are
identical for all variants, which makes the contrasts paired.

FULL POOL (SECONDARY)
----------------------
AUPRC and AUROC over all candidates of the fold; the chance level of the AUPRC is the fold's PREVALENCE (displayed),
not 0.5: without it an AUPRC of 0.05 would look weak although it is several times chance.

BOOTSTRAP OVER THE POSITIVE DRUGS
-----------------------------------
The cross-validation seeds reuse the SAME drugs: averaging over seeds and folds underestimates the
variance. The POSITIVE drugs are therefore resampled (with replacement) and the AUPRC of each list is recomputed with
weights: a positive drawn ``m`` times weighs ``m`` (equivalent to duplicating it), the negatives weigh ``c`` so that
total positive weight = total negative weight (the list stays balanced). A fold with no positive drawn is ignored.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..eval.paper_metric import average_precision, list_metrics


def weighted_average_precision(scores, labels, weights) -> float:
    """Weighted AP (ties grouped); matches ``sklearn.average_precision_score(sample_weight=...)``."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    tot = float((w * y).sum())
    if tot <= 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    tps, fps = np.cumsum(w * y), np.cumsum(w * (1 - y))
    ends = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp, fp = tps[ends], fps[ends]
    den = tp + fp
    prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)   # head of the list at zero weight: 0/0, no effect (recall unchanged)
    rec = tp / tot
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


@lru_cache(maxsize=None)
def balanced_chance(k: int, n_sim: int = 4000) -> float:
    """EXPECTED AUPRC of a random ranking on a balanced list of ``k`` positives and ``k`` negatives.

    Why not simply say 0.5: 0.5 is the limit as ``k`` grows. For small ``k`` the AP of a random order is
    higher (k=1: exactly 0.75, cf. tests/test_paper_metric.py); with ~5 positives per fold "chance" is ~0.6, not 0.5.
    Comparing a fold's AUPRC to 0.5 would therefore be too lenient: this value is printed alongside.
    """
    rng = np.random.default_rng([12345, k])
    y = np.r_[np.ones(k), np.zeros(k)]
    return float(np.mean([average_precision(rng.random(2 * k), y) for _ in range(n_sim)]))


def balanced_negatives(pos: np.ndarray, neg: np.ndarray, cv_seed: int, fold: int, n_draws: int, neg_seed: int) -> List[np.ndarray]:
    """``n_draws`` sets of ``len(pos)`` distinct negatives, drawn from ``neg``; independent of the variant."""
    if len(pos) == 0:
        return []
    if len(neg) < len(pos):
        raise ValueError(f"{len(neg)} negatives for {len(pos)} positives: a balanced list is impossible")
    out = []
    for d in range(n_draws):
        rng = np.random.default_rng([neg_seed, cv_seed, fold, d])
        out.append(np.sort(rng.choice(neg, size=len(pos), replace=False)))
    return out


def fold_metrics(scores: np.ndarray, y: np.ndarray, test_idx: np.ndarray, neg_draws: List[np.ndarray],
                 tie_seed: int = 0) -> Dict[str, float]:
    """Metrics of ONE fold for ONE variant. ``scores``: one score per candidate (indexed globally)."""
    from sklearn.metrics import roc_auc_score
    yt, st = y[test_idx], scores[test_idx]
    pos = test_idx[yt == 1]
    out: Dict[str, float] = {"n_pos": float(len(pos)), "n_test": float(len(test_idx)), "prevalence": float(yt.mean())}
    if len(pos) == 0:
        return out
    bal = [list_metrics(scores[np.r_[pos, n]], np.r_[np.ones(len(pos)), np.zeros(len(n))].astype(int),
                        np.random.default_rng(tie_seed))["auprc"] for n in neg_draws]
    out["bal_auprc"] = float(np.mean(bal))
    out["bal_chance"] = balanced_chance(len(pos))
    full = list_metrics(st, yt, np.random.default_rng(tie_seed))
    out.update(full_auprc=full["auprc"], ap10=full["ap10"], recall10=full["recall10"],
               full_auroc=float(roc_auc_score(yt, st)) if 0 < yt.sum() < len(yt) else float("nan"))
    return out


def paired_bootstrap(records: Sequence[dict], a: str, b: str, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Contrast ``a - b`` on the PRIMARY metric, bootstrap over the positive drugs.

    ``records``: one dict per (seed, fold, draw) with ``pos`` (global indices of the positives), ``neg`` (indices of the
    list's negatives) and ``scores`` ({variant: score vector}). Returns the observed difference, the 95 % percentile
    CI, and the share of replicates > 0.
    """
    all_pos = np.unique(np.concatenate([np.asarray(r["pos"]) for r in records if len(r["pos"])]))
    pos_row = {int(d): i for i, d in enumerate(all_pos)}
    rng = np.random.default_rng(seed)

    def stat(mult: np.ndarray) -> float:
        diffs = []
        for r in records:
            pos, neg = np.asarray(r["pos"]), np.asarray(r["neg"])
            m = mult[[pos_row[int(p)] for p in pos]]
            if m.sum() == 0:
                continue
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            w = np.r_[m, np.full(len(neg), m.sum() / len(neg))]
            ap = [weighted_average_precision(r["scores"][v][np.r_[pos, neg]], y, w) for v in (a, b)]
            diffs.append(ap[0] - ap[1])
        return float(np.mean(diffs)) if diffs else float("nan")

    obs = stat(np.ones(len(all_pos)))
    boots = np.asarray([stat(rng.multinomial(len(all_pos), np.full(len(all_pos), 1 / len(all_pos))).astype(float))
                        for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"diff": obs, "lo": float(lo), "hi": float(hi), "p_gt0": float(np.nanmean(boots > 0)), "n_pos": float(len(all_pos))}
