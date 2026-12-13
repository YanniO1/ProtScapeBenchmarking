"""Per-gene vector store, input variants, and drug bags.

ONE STORE, FOUR VARIANTS, A SINGLE ``rows``
--------------------------------------------
The instances of all target genes are stored ONCE (``table``). A drug's bag = the concatenation
of its target genes' bags (FLAT bag, no two-level pooling). A variant copies nothing: it changes either
the table or the gene -> source bag mapping.

* ``real``     : gene ``g`` uses its own bag.
* ``permuted`` : gene ``g`` uses the WHOLE bag of gene ``perm[g]`` (same scheme as arm B: a single-cycle
  derangement, ``features/permutation.cyclic_derangement``). The bags are moved whole; the multiset of vectors and the
  number of targets per drug are preserved. The bag SIZE of a drug, however, changes (it receives other genes' bags):
  that is inherent to a permutation between genes of different sizes, and it is measured (``size_shift``).
* ``random``   : one FIXED Gaussian vector per gene, repeated over the whole size of its bag (bag sizes preserved).
  Scale: see below.

WHY STANDARDISE
----------------
The inputs are centred and scaled per dimension (statistics of the real instances, no label) for ALL
variants. A random control "at the Xavier scale" of the graph (standard deviation ~0.0085) would not have the same scale as these
inputs: after standardisation, N(0, 1) IS the scale of the real vectors, which is the intended comparison. (Deviation accepted from
the letter of the request; no effect on the ranking of the variants for a linear/gated head trained by Adam.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..features.permutation import cyclic_derangement


@dataclass
class GeneStore:
    genes: np.ndarray        # (G,) cles de genes (node_index)
    offsets: np.ndarray      # (G+1,) start of each bag in ``instances``
    instances: np.ndarray    # (N, D) float32, BRUTES
    mean: np.ndarray = None
    std: np.ndarray = None

    def standardize(self) -> "GeneStore":
        """Centres and scales per dimension, in blocks (no 1.5 GB float64 copy)."""
        x, n = self.instances, self.instances.shape[0]
        s1 = np.zeros(x.shape[1]); s2 = np.zeros(x.shape[1])
        for a in range(0, n, 50_000):
            c = x[a:a + 50_000].astype(np.float64)
            s1 += c.sum(0); s2 += (c * c).sum(0)
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
        std[std < 1e-8] = 1.0
        out = np.empty_like(x, dtype=np.float32)
        for a in range(0, n, 50_000):
            out[a:a + 50_000] = ((x[a:a + 50_000] - mean) / std).astype(np.float32)
        return GeneStore(self.genes, self.offsets, out, mean, std)

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.offsets)


@dataclass
class VariantInputs:
    table: np.ndarray                 # (M, D) float32
    bag_rows: List[np.ndarray]        # par medicament : lignes de ``table``
    name: str


def build_variant(name: str, store: GeneStore, drug_targets: Sequence[np.ndarray], seed: int) -> VariantInputs:
    """``name`` in {real, permuted, random}. ``drug_targets``: gene keys per drug (all in ``store.genes``)."""
    pos = {int(g): i for i, g in enumerate(store.genes)}
    G = len(store.genes)
    if name == "real":
        src, table = np.arange(G), store.instances
    elif name == "permuted":
        src, table = cyclic_derangement(G, seed), store.instances
    elif name == "random":
        vec = np.random.default_rng([seed, 7]).standard_normal((G, store.instances.shape[1])).astype(np.float32)
        table = vec
        src = np.arange(G)  # each instance of gene g points to row g: bag sizes preserved, vector repeated
    else:
        raise ValueError(name)
    per_gene: List[np.ndarray] = []
    for g in range(G):
        s = int(src[g])
        r = np.arange(store.offsets[s], store.offsets[s + 1])
        per_gene.append(np.full(len(r), g, dtype=np.int64) if name == "random" else r)
    bags = [np.concatenate([per_gene[pos[int(g)]] for g in t]) for t in drug_targets]
    return VariantInputs(table, bags, name)


def size_shift(real: VariantInputs, other: VariantInputs) -> Dict[str, float]:
    a = np.asarray([len(b) for b in real.bag_rows], dtype=np.float64)
    b = np.asarray([len(b) for b in other.bag_rows], dtype=np.float64)
    return {"mean_abs_change": float(np.abs(a - b).mean()), "corr": float(np.corrcoef(a, b)[0, 1]),
            "total_real": float(a.sum()), "total_other": float(b.sum())}


def make_batch(v: VariantInputs, idx: Sequence[int], table_t, device):
    """``(x, offsets)`` for drugs ``idx``; ``table_t``: the table already on ``device``."""
    import torch
    rows = [v.bag_rows[int(i)] for i in idx]
    lens = np.asarray([len(r) for r in rows], dtype=np.int64)
    offs = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    ridx = torch.from_numpy(np.concatenate(rows)).to(device)
    return table_t[ridx], torch.from_numpy(offs).to(device)
