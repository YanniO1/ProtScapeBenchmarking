"""Folds grouped by target signature, and internal validation.

WHY GROUPED FOLDS (anti-leak guard, §7 of the request)
---------------------------------------------------------
Salts, esters and derivatives of the same active substance have the SAME set of targets, hence exactly the same bag:
if one is in training and the other in test, the model "recognises" the bag without generalising anything. They are therefore
grouped by signature = set of COVERED targets (the bag's identity, the model's input), using
``StratifiedGroupKFold``: never two folds for the same signature, classes spread as evenly as possible.

The internal validation (early stopping) is taken FROM the training set, grouped the same way: nothing
is ever tuned on the test fold.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import numpy as np


def signatures(targets: Sequence[np.ndarray]) -> np.ndarray:
    """One group integer per drug: same set of covered targets -> same integer."""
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
    """``(fit, val)``: one of the ``n_splits`` internal folds (the first) becomes validation, groups respected."""
    from sklearn.model_selection import StratifiedGroupKFold
    sk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + 10_000)
    fit, val = next(iter(sk.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx])))
    return train_idx[fit], train_idx[val]
