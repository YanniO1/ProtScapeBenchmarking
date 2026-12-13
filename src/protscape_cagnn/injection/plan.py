"""Plan d'injection : quelles features vont sur quels noeuds, pour un bras donne.

Fonction pure (numpy), testable sans TxGNN. La permutation (bras B et E) est
appliquee APRES restriction aux genes apparies : on ne permute qu'entre genes qui
recevront effectivement un vecteur, sinon un vecteur serait « perdu » sur un gene
sans noeud et la couverture ne serait plus identique entre les bras.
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
    """``None`` pour A (rien a injecter) et F (vecteur constant : pas de features ProtScape).

    G (``mean_plus_xavier``) recoit la moyenne non permutee ; J et K (``h1_mean``) la moyenne, permutee pour K (meme permutation que B) ; le melange avec le Xavier se fait dans ``train.py``.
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
