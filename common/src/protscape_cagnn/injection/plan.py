"""Injection plan: which features go onto which nodes, for a given arm.

Pure function (numpy), testable without TxGNN. The permutation (arms B and E) is
applied AFTER restriction to the matched genes: permutation only happens between genes that
will actually receive a vector, otherwise a vector would be "lost" on a gene
with no node and coverage would no longer be identical between the arms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..features.bags import gather_bags
from ..features.io import LoadedFeatures
from ..features.permutation import cyclic_derangement
from ..runner.arms import Arm


@dataclass
class InjectionPlan:
    node_rows: np.ndarray                 # (m,) noeuds PrimeKG recevant un vecteur ProtScape
    mean: Optional[np.ndarray] = None     # (m, d)  bras B, C
    instances: Optional[np.ndarray] = None  # (N, d) bras D, E
    offsets: Optional[np.ndarray] = None    # (m + 1,)
    ctx_index: Optional[np.ndarray] = None


def make_plan(arm: Arm, feats: LoadedFeatures, feature_rows: np.ndarray, node_rows: np.ndarray,
              perm_seed: int) -> Optional[InjectionPlan]:
    """``None`` for A (nothing to inject) and F (constant vector: no ProtScape features).

    G (``mean_plus_xavier``) receives the unpermuted mean; J and K (``h1_mean``) the mean, permuted for K (same permutation as B); the mixing with Xavier happens in ``train.py``.
    """
    if not arm.needs_features:
        return None
    m = len(feature_rows)
    perm = cyclic_derangement(m, perm_seed) if arm.permuted else None
    if arm.source in ("mean", "mean_plus_xavier", "h1_mean"):
        mean = feats.mean[feature_rows]
        return InjectionPlan(node_rows, mean=mean[perm] if perm is not None else mean)
    inst, off, ctx = gather_bags(feats.instances, feats.offsets, feats.ctx_index, feature_rows)
    if perm is not None:
        inst, off, ctx = gather_bags(inst, off, ctx, perm)
    return InjectionPlan(node_rows, instances=inst, offsets=off, ctx_index=ctx)
