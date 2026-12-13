"""Plis groupes par signature de cibles, et validation interne.

POURQUOI DES PLIS GROUPES (garde anti-fuite, §7 de la demande)
--------------------------------------------------------------
Sels, esters et derives d'un meme principe actif ont le MEME ensemble de cibles, donc exactement le meme sac :
si l'un est en entrainement et l'autre en test, le modele « reconnait » le sac sans rien generaliser. On groupe donc par
signature = ensemble des cibles COUVERTES (c'est l'identite du sac, l'entree du modele), et on utilise
``StratifiedGroupKFold`` : jamais deux plis pour une meme signature, classes reparties au mieux.

La validation interne (arret precoce) est prise DANS le jeu d'entrainement, groupee de la meme facon : on ne regle
jamais rien sur le pli de test.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import numpy as np


def signatures(targets: Sequence[np.ndarray]) -> np.ndarray:
    """Un entier de groupe par medicament : meme ensemble de cibles couvertes -> meme entier."""
    seen = {}
    out = np.empty(len(targets), dtype=np.int64)
    for i, t in enumerate(targets):
        out[i] = seen.setdefault(tuple(int(x) for x in t), len(seen))
    return out


def outer_folds(y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedGroupKFold
    sk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in sk.split(np.zeros(len(y)), y, groups)]


def inner_split(train_idx: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int,
                n_splits: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """``(fit, val)`` : un des ``n_splits`` plis internes (le premier) devient la validation, groupes respectes."""
    from sklearn.model_selection import StratifiedGroupKFold
    sk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + 10_000)
    fit, val = next(iter(sk.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx])))
    return train_idx[fit], train_idx[val]
