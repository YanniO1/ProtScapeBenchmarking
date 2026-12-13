"""Builds the ProtScape features for injection into TxGNN/CellAwareGNN.

Replaces ``TxGNN/legacy/cluster/build_features.py`` (never run), fixing its
divergences from docs/00-contexte.md §7.5 (see ``projection.py``):

* ONE transformation (projection, centring, scale) for the instances AND the
  mean; the mean is derived from the transformed instances, so arms C and D
  share the same reference frame;
* explicit checks that make the script fail: 207 contexts of 1,536 dimensions,
  ``len(names[cid]) == emb[cid].shape[0]``, no duplicate gene within a
  context, 14,782 genes;
* in addition to the six outputs of §7.5: ``ctx_names.txt`` (name of each index
  of ``ctx_index``, without which it is unreadable), ``shift.npy`` and
  ``transform.json`` (scale, seed, target), to reproduce and audit.

Command (``-I`` is mandatory:
the ``.pt`` file comes from a third-party release, a pickle is executable code,
and isolation prevents a module planted in the current folder from being imported) ::

    python -I src/protscape_cagnn/features/build.py \\
      --emb $CAGNN_BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt \\
      --out $CAGNN_ROOT/features

Expected outputs: ``genes 14782``, ``mean (14782, 100)``, standard deviation of
the mean equal to the target (0.008486 for ``gene/protein``), zero column
means.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence

import numpy as np
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[5])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

if __package__ in (None, ""):  # direct launch under ``python -I``: -I removes the script's path
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from protscape_cagnn.features.bags import (Expect, FeatureBuildError, bag_means,  # type: ignore
                                               build_index, resolve_key, validate_inputs)
    from protscape_cagnn.features.projection import (fit_transform, make_projection,  # type: ignore
                                                     xavier_target_std)
else:
    from .bags import Expect, FeatureBuildError, bag_means, build_index, resolve_key, validate_inputs
    from .projection import fit_transform, make_projection, xavier_target_std

#: Tolerances of the post-conditions. Relative 1e-4 on the standard deviation: the mean is
#: stored in float32 (relative error of the order of 1e-7 per value); 1e-4 leaves an
#: honest margin without hiding a real reference-frame error (which is counted in %).
STD_RTOL = 1e-4
#: Column means: 1e-6 absolute, i.e. ~1e-4 of the target standard deviation (8.5e-3).
COLMEAN_ATOL = 1e-6


@dataclass
class FeatureSet:
    genes: List[str]
    offsets: np.ndarray       # int64 (n_genes + 1,)
    instances: np.ndarray     # float32 (N, dim), transformees
    ctx_index: np.ndarray     # int32 (N,)
    mean: np.ndarray          # float32 (n_genes, dim), DERIVEE des instances transformees
    proj: np.ndarray          # float32 (dim_in, dim)
    shift: np.ndarray         # float32 (dim,)
    scale: float
    target_std: float
    ctx_names: List[str]      # ALWAYS text, even if cell_ids holds integers (see build_feature_set)
    seed: int
    n_nodes: int

    def save(self, out: str) -> None:
        """Writes the outputs of §7.5 plus ``ctx_names.txt``, ``shift.npy``, ``transform.json``."""
        # All text is prepared BEFORE writing anything: a first real launch crashed
        # while writing ctx_names.txt (integers) and left a half-written folder
        # (genes.txt and an empty ctx_names.txt). A typing error must fail here, leaving nothing.
        genes_txt = "\n".join(str(g) for g in self.genes) + "\n"
        ctx_txt = "\n".join(str(c) for c in self.ctx_names) + "\n"
        meta = {"scale": float(self.scale), "target_std": float(self.target_std), "seed": int(self.seed),
                "n_nodes": int(self.n_nodes), "dim_out": int(self.mean.shape[1]),
                "n_genes": len(self.genes), "n_instances": int(self.instances.shape[0])}
        meta_txt = json.dumps(meta, indent=2)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "genes.txt"), "w") as fh:
            fh.write(genes_txt)
        with open(os.path.join(out, "ctx_names.txt"), "w") as fh:
            fh.write(ctx_txt)
        np.save(os.path.join(out, "offsets.npy"), self.offsets)
        np.save(os.path.join(out, "instances.npy"), self.instances)
        np.save(os.path.join(out, "ctx_index.npy"), self.ctx_index)
        np.save(os.path.join(out, "mean.npy"), self.mean)
        np.save(os.path.join(out, "proj.npy"), self.proj)
        np.save(os.path.join(out, "shift.npy"), self.shift)
        with open(os.path.join(out, "transform.json"), "w") as fh:
            fh.write(meta_txt)


def _as_float32(x) -> np.ndarray:
    """torch tensor (mmap) or ndarray -> float32 ndarray, without importing torch here."""
    if hasattr(x, "float") and hasattr(x, "numpy"):
        return x.float().numpy()
    return np.asarray(x, dtype=np.float32)


def build_feature_set(embeddings: Mapping[object, object], names: Mapping[object, Sequence[str]],
                      cell_ids: Sequence[object], dim: int = 100, n_nodes: int = 27671, seed: int = 0,
                      expect: Expect = Expect(), verbose: bool = False) -> FeatureSet:
    """Pure function: per-context embeddings -> projected, centred, scaled features.

    Why a function separate from ``main``: it can be tested on small synthetic
    tensors, without the 6.9 GB or torch.
    """
    cell_ids = list(cell_ids)
    # Context identifiers: INTEGERS in the release, not text. They are used as lookup
    # keys as they are (resolve_key also tries the text form), and are converted to text
    # ONCE, here, for everything that gets written (ctx_names.txt). ctx_index is an index of
    # POSITION in cell_ids: it does not depend on the type of the names.
    ctx_names = [str(c) for c in cell_ids]
    emb_by = {c: resolve_key(embeddings, c, "embeddings") for c in cell_ids}
    names = {c: resolve_key(names, c, "protein_names") for c in cell_ids}
    validate_inputs({c: tuple(emb_by[c].shape) for c in cell_ids}, names, cell_ids, expect)

    genes, offsets, order, ctx_index = build_index(names, cell_ids)
    if len(genes) != expect.n_genes:
        raise FeatureBuildError(f"{len(genes)} genes, {expect.n_genes} attendus")

    proj = make_projection(expect.dim_in, dim, seed)
    lens = [len(names[c]) for c in cell_ids]
    rows = np.concatenate([[0], np.cumsum(lens)])
    projected = np.empty((int(rows[-1]), dim), dtype=np.float32)
    for ci, cid in enumerate(cell_ids):  # one context at a time: the .pt is read by mmap
        projected[rows[ci]:rows[ci + 1]] = _as_float32(emb_by[cid]) @ proj
        if verbose and ci % 50 == 0:
            print("  context %d/%d" % (ci, len(cell_ids)), flush=True)
    instances = projected[order]
    del projected

    target_std = xavier_target_std(n_nodes, dim)
    transform = fit_transform(bag_means(instances, offsets), target_std)
    transform.apply_inplace(instances)
    mean = bag_means(instances, offsets).astype(np.float32)  # DERIVEE des instances transformees

    std = float(mean.std(dtype=np.float64))
    colmax = float(np.abs(mean.mean(axis=0, dtype=np.float64)).max())
    if abs(std - target_std) > STD_RTOL * target_std:
        raise FeatureBuildError(f"standard deviation of the mean {std:.6f} != target {target_std:.6f} (rtol {STD_RTOL})")
    if colmax > COLMEAN_ATOL:
        raise FeatureBuildError(f"moyenne par colonne non nulle : {colmax:.2e} > {COLMEAN_ATOL:.0e}")

    return FeatureSet(genes, offsets, instances, ctx_index.astype(np.int32), mean, proj,
                      transform.shift, transform.scale, target_std, ctx_names, seed, n_nodes)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--emb", required=True, help="chemin de protein_embeddings.pt")
    ap.add_argument("--out", required=True, help="dossier de sortie")
    ap.add_argument("--dim", type=int, default=100, help="dimension cible, doit valoir n_inp du modele")
    ap.add_argument("--n-nodes", type=int, default=27671,
                    help="number of PrimeKG gene/protein nodes (Xavier scale)")
    ap.add_argument("--seed", type=int, default=0,
                    help="projection seed: fixed, shared by all arms and all seeds")
    args = ap.parse_args(argv)

    import torch  # late import: the rest of the module does not need it

    # weights_only=True: a pickle is executable code; mmap=True: no 6.9 GB in RAM.
    blob = torch.load(args.emb, map_location="cpu", weights_only=True, mmap=True)
    cell_ids = list(blob["cell_ids"])
    print("contexts: %d" % len(cell_ids))
    fs = build_feature_set(blob["embeddings"], blob["protein_names"], cell_ids,
                           dim=args.dim, n_nodes=args.n_nodes, seed=args.seed, verbose=True)
    fs.save(args.out)

    sizes = np.diff(fs.offsets)
    print("genes %d | sac median %d, max %d, taille 1 : %d"
          % (len(fs.genes), int(np.median(sizes)), int(sizes.max()), int((sizes == 1).sum())))
    print("mean %s  standard deviation %.6f (target %.6f)  factor %.4f"
          % (fs.mean.shape, fs.mean.std(dtype=np.float64), fs.target_std, fs.scale))
    print("instances %s (%.0f Mo)" % (fs.instances.shape, fs.instances.nbytes / 1e6))
    print("ecrit dans %s" % args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
