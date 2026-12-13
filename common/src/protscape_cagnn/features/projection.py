"""Random projection 1536 -> 100, centring and rescaling to the Xavier scale.

WHY A RANDOM PROJECTION (docs/00-contexte.md §7.1)
--------------------------------------------------
ProtScape delivers 1,536 dimensions; TxGNN expects 100 (``n_inp``). The chosen
route is a fixed Gaussian projection, normalised by ``sqrt(dim_out)`` to
preserve norms in expectation (Johnson-Lindenstrauss). The seed is FIXED and
shared by all arms and all training seeds: the projection is not an
experimental factor, it must not vary.

WHY A SINGLE TRANSFORMATION FOR THE INSTANCES AND THE MEAN
----------------------------------------------------------
Arms C (mean) and D (attention) must be in the SAME reference frame, otherwise
their contrast mixes the effect of attention with that of a per-dimension
shift. The transformation (projection, centring, scale) is therefore defined
ONCE, then applied to the instances; the mean is then DERIVED from the
transformed instances (see ``bags.bag_means``).

An earlier version (``TxGNN/legacy/cluster/build_features.py``) scaled the
instances and the mean, then centred ONLY the mean, after scaling: the final
standard deviation of the mean was then below the target whenever the column
means were not zero, and the instances stayed shifted relative to the mean.


WHY CENTRING AND SCALE ARE COMPUTED ON THE PER-GENE MEANS
---------------------------------------------------------
The target is "the standard deviation of the per-gene mean equals that of the
Xavier of the targeted type" (§2.3, §7.1). The transformation is affine,
``T(x) = (x - shift) * scale``, so the mean of the transformed instances is
``T`` of the mean: choosing ``shift`` = column mean of the per-gene means makes
the derived mean exactly centred, and ``scale = target / std`` gives it exactly
the target standard deviation. The INSTANCES have a larger standard deviation
than the target (the mean of a bag reduces variance): this is intended, the
same transformation applies to both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def make_projection(dim_in: int, dim_out: int, seed: int) -> np.ndarray:
    """``(dim_in, dim_out)`` float32 matrix, entries N(0, 1/dim_out).

    Why ``default_rng(seed)`` then ``standard_normal`` then ``/ sqrt(dim_out)``:
    it is exactly the construction of §7.1 and of the earlier version, so the
    same seed gives the same matrix again.
    """
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((dim_in, dim_out)).astype(np.float32)
    proj /= np.sqrt(dim_out)
    return proj


def xavier_target_std(n_nodes: int, dim: int) -> float:
    """Standard deviation of ``xavier_uniform_`` on ``(n_nodes, dim)`` (§2.3).

    ``fan_in = dim``, ``fan_out = n_nodes``, ``bound = sqrt(6 / (dim + n_nodes))``,
    standard deviation = ``bound / sqrt(3)``. For ``gene/protein`` (27,671 nodes,
    100 dimensions): about 0.008486. The scale depends on the number of nodes of
    the type because ``fan_out`` counts them: any injection must reproduce the
    scale of the TARGETED type, otherwise propagation is unbalanced.
    """
    bound = np.sqrt(6.0 / (dim + n_nodes))
    return float(bound / np.sqrt(3.0))


@dataclass(frozen=True)
class AffineTransform:
    """``T(x) = (x - shift) * scale``, appliquee a l'identique partout."""

    shift: np.ndarray  # (dim,) float32
    scale: float

    def apply_inplace(self, x: np.ndarray) -> np.ndarray:
        """Transforms ``x`` (float32) in place, without copy: the instances weigh ~450 MB."""
        x -= self.shift.astype(np.float32)
        x *= np.float32(self.scale)
        return x

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Out-of-place version, for tests and small arrays."""
        return self.apply_inplace(np.array(x, dtype=np.float32, copy=True))


def fit_transform(bag_means_raw: np.ndarray, target_std: float) -> AffineTransform:
    """Chooses ``shift`` and ``scale`` so that the derived mean is centred with the target standard deviation.

    ``bag_means_raw``: per-gene means of the projected but NOT transformed
    instances, ``(n_genes, dim)``. Computed in float64: the standard deviation is
    computed over ~1.5 M values, and the only residual error should be that of the
    final float32 storage.
    """
    m = np.asarray(bag_means_raw, dtype=np.float64)
    shift = m.mean(axis=0)
    std = float((m - shift).std())
    if not std > 0.0:
        raise ValueError("zero standard deviation of the per-gene means: cannot rescale")
    return AffineTransform(shift=shift.astype(np.float32), scale=target_std / std)
