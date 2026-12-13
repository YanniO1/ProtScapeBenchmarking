"""Permutation of the features between genes: the control of the shuffled arms.

WHY A PERMUTATION AND NOT XAVIER (§8)
-------------------------------------
A contrast with Xavier confounds three things: the distribution of the values,
the partial coverage (14,782 genes out of 27,671) and the biological content.
Permuting ProtScape between genes keeps the distribution and the coverage
exactly, and destroys only the gene <-> vector pairing. The same 14,782 genes
receive a (permuted) ProtScape vector and the same 12,828 keep their Xavier one.

WHY A SINGLE CYCLE (NO FIXED POINT)
-----------------------------------
A uniform permutation has one fixed point on average: a gene would keep its own
vector and the control would not be a real control for it. A random permutation
is therefore composed with a cyclic shift: a single cycle of length ``n``, no
fixed point (for ``n >= 2``). The seed is explicit.

THE SAME PERMUTATION FOR THE MEAN AND FOR THE BAGS
--------------------------------------------------
With the same seed, ``permute_mean`` and ``permute_bags`` give a gene the mean
vector, respectively the WHOLE bag, of the same source gene. A bag is moved
whole: permuting instances one by one would also break the internal structure
of the bag, which is another factor. (Project decision of 2026-12-09: arm E is
the control of attention on permuted features; the exact composition of the arms
is formalised later in ``runner/arms.py``.)
"""

from __future__ import annotations

import numpy as np

from .bags import FeatureBuildError, gather_bags


def cyclic_derangement(n: int, seed: int) -> np.ndarray:
    """``perm`` of length ``n``: gene ``g`` receives the features of gene ``perm[g]``."""
    if n < 2:
        raise FeatureBuildError("a permutation without fixed point needs at least 2 genes")
    p = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[p] = np.roll(p, -1)  # p[i] receives the vector of p[i+1]: a single cycle
    return perm


def permute_mean(mean: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return mean[perm]


def permute_bags(instances: np.ndarray, offsets: np.ndarray, ctx_index: np.ndarray, perm: np.ndarray):
    """The bag of gene ``g`` becomes the bag of gene ``perm[g]``. Returns ``(instances, offsets, ctx_index)``."""
    return gather_bags(instances, offsets, ctx_index, perm)
