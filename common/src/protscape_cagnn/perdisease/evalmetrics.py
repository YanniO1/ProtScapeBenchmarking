"""Metriques par pli : liste equilibree (PRIMAIRE), pool complet (secondaire), et bootstrap sur les medicaments positifs.

LISTE EQUILIBREE (PRIMAIRE)
---------------------------
Tous les positifs du pli de test + autant de negatifs du pli de test tires au hasard, 10 tirages, moyenne des AUPRC.
Niveau de hasard : 0,5 en limite, mais plus haut pour peu de positifs (``balanced_chance`` : ~0,6 pour k=5), imprime a cote. Les tirages ne dependent QUE de ``(graine de negatifs, graine de validation croisee, pli, tirage)`` : ils sont
identiques pour toutes les variantes, ce qui rend les contrastes appaires.

POOL COMPLET (SECONDAIRE)
-------------------------
AUPRC et AUROC sur tous les candidats du pli ; le niveau de hasard de l'AUPRC est la PREVALENCE du pli (affichee),
pas 0,5 : sans elle une AUPRC de 0,05 paraitrait faible alors qu'elle vaut plusieurs fois le hasard.

BOOTSTRAP SUR LES MEDICAMENTS POSITIFS
--------------------------------------
Les graines de validation croisee reutilisent les MEMES medicaments : moyenner sur graines et plis sous-estime la
variance. On re-echantillonne donc les medicaments POSITIFS (avec remise) et on recalcule l'AUPRC de chaque liste avec
des poids : un positif tire ``m`` fois pese ``m`` (equivaut a le dupliquer), les negatifs pesent ``c`` pour que
poids positifs total = poids negatifs total (la liste reste equilibree). Un pli sans positif tire est ignore.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..eval.paper_metric import average_precision, list_metrics


def weighted_average_precision(scores, labels, weights) -> float:
    """AP a poids (egalites groupees) ; coincide avec ``sklearn.average_precision_score(sample_weight=...)``."""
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
    prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)   # tete de liste a poids nul : 0/0, sans effet (rappel inchange)
    rec = tp / tot
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


@lru_cache(maxsize=None)
def balanced_chance(k: int, n_sim: int = 4000) -> float:
    """AUPRC ATTENDUE d'un classement aleatoire sur une liste equilibree de ``k`` positifs et ``k`` negatifs.

    Pourquoi ne pas simplement dire 0,5 : 0,5 est la limite quand ``k`` grandit. Pour ``k`` petit l'AP d'un ordre aleatoire est plus
    haute (k=1 : exactement 0,75, cf. tests/test_paper_metric.py) ; avec ~5 positifs par pli le « hasard » est ~0,6, pas 0,5.
    Comparer une AUPRC de pli a 0,5 serait donc trop indulgent : on imprime cette valeur a cote.
    """
    rng = np.random.default_rng([12345, k])
    y = np.r_[np.ones(k), np.zeros(k)]
    return float(np.mean([average_precision(rng.random(2 * k), y) for _ in range(n_sim)]))


def balanced_negatives(pos: np.ndarray, neg: np.ndarray, cv_seed: int, fold: int, n_draws: int, neg_seed: int) -> List[np.ndarray]:
    """``n_draws`` jeux de ``len(pos)`` negatifs distincts, tires dans ``neg`` ; independants de la variante."""
    if len(pos) == 0:
        return []
    if len(neg) < len(pos):
        raise ValueError(f"{len(neg)} negatifs pour {len(pos)} positifs : liste equilibree impossible")
    out = []
    for d in range(n_draws):
        rng = np.random.default_rng([neg_seed, cv_seed, fold, d])
        out.append(np.sort(rng.choice(neg, size=len(pos), replace=False)))
    return out


def fold_metrics(scores: np.ndarray, y: np.ndarray, test_idx: np.ndarray, neg_draws: List[np.ndarray],
                 tie_seed: int = 0) -> Dict[str, float]:
    """Metriques d'UN pli pour UNE variante. ``scores`` : un score par candidat (indexe globalement)."""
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
    """Contraste ``a - b`` sur la metrique PRIMAIRE, bootstrap sur les medicaments positifs.

    ``records`` : un dict par (graine, pli, tirage) avec ``pos`` (indices globaux des positifs), ``neg`` (indices des
    negatifs de la liste) et ``scores`` ({variante: vecteur de scores}). Renvoie la difference observee, l'IC 95 %
    percentile et la part de replicats > 0.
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
