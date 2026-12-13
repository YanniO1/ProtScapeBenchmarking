"""Permutation des features entre genes : le temoin des bras permutes.

POURQUOI UNE PERMUTATION ET NON XAVIER (§8)
-------------------------------------------
Un contraste avec Xavier confond trois choses : la distribution des valeurs, la
couverture partielle (14 782 genes sur 27 671) et le contenu biologique. Permuter
ProtScape entre genes conserve exactement la distribution et la couverture, et
ne detruit que l'appariement gene <-> vecteur. Les memes 14 782 genes recoivent
un vecteur ProtScape (permute) et les memes 12 828 gardent leur Xavier.

POURQUOI UN SEUL CYCLE (SANS POINT FIXE)
----------------------------------------
Une permutation uniforme a en moyenne un point fixe : un gene garderait son
propre vecteur et le temoin ne serait pas un vrai temoin pour lui. On compose
donc une permutation aleatoire avec un decalage cyclique : un seul cycle de
longueur ``n``, aucun point fixe (pour ``n >= 2``). La graine est explicite.

LA MEME PERMUTATION POUR LA MOYENNE ET POUR LES SACS
----------------------------------------------------
Avec la meme graine, ``permute_mean`` et ``permute_bags`` donnent a un gene le
vecteur moyen, respectivement le sac COMPLET, du meme gene source. Un sac est
deplace en entier : permuter les instances une a une casserait aussi la
structure interne du sac, ce qui est un autre facteur. (Decision du projet
le 2026-12-09 : le bras E est le controle de l'attention sur features permutees ;
la composition exacte des bras est formalisee plus tard dans ``runner/arms.py``.)
"""

from __future__ import annotations

import numpy as np

from .bags import FeatureBuildError, gather_bags


def cyclic_derangement(n: int, seed: int) -> np.ndarray:
    """``perm`` de longueur ``n`` : le gene ``g`` recoit les features du gene ``perm[g]``."""
    if n < 2:
        raise FeatureBuildError("une permutation sans point fixe exige au moins 2 genes")
    p = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[p] = np.roll(p, -1)  # p[i] recoit le vecteur de p[i+1] : un seul cycle
    return perm


def permute_mean(mean: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return mean[perm]


def permute_bags(instances: np.ndarray, offsets: np.ndarray, ctx_index: np.ndarray, perm: np.ndarray):
    """Le sac du gene ``g`` devient le sac du gene ``perm[g]``. Renvoie ``(instances, offsets, ctx_index)``."""
    return gather_bags(instances, offsets, ctx_index, perm)
