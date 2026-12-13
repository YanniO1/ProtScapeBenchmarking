"""Construit les features ProtScape pour l'injection dans TxGNN/CellAwareGNN.

Remplace ``TxGNN/legacy/cluster/build_features.py`` (jamais execute) en corrigeant
ses divergences avec docs/00-contexte.md §7.5 (voir ``projection.py``) :

* UNE transformation (projection, centrage, echelle) pour les instances ET la
  moyenne ; la moyenne est derivee des instances transformees, donc les bras C
  et D sont dans le meme repere ;
* controles explicites qui font echouer le script : 207 contextes de 1 536
  dimensions, ``len(names[cid]) == emb[cid].shape[0]``, aucun gene en double
  dans un contexte, 14 782 genes ;
* en plus des six sorties du §7.5 : ``ctx_names.txt`` (nom de chaque indice de
  ``ctx_index``, sans quoi ce dernier est illisible), ``shift.npy`` et
  ``transform.json`` (echelle, graine, cible), pour reproduire et auditer.

Commande (``-I`` obligatoire :
le fichier ``.pt`` vient d'une release tierce, un pickle est du code executable,
et l'isolement evite qu'un module plante dans le dossier courant soit importe) ::

    python -I src/protscape_cagnn/features/build.py \\
      --emb $CAGNN_BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt \\
      --out $CAGNN_ROOT/features

Sorties attendues : ``genes 14782``, ``mean (14782, 100)``, ecart-type de la
moyenne egal a la cible (0,008486 pour ``gene/protein``), moyennes par colonne
nulles.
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

if __package__ in (None, ""):  # lancement direct sous ``python -I`` : -I retire le chemin du script
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from protscape_cagnn.features.bags import (Expect, FeatureBuildError, bag_means,  # type: ignore
                                               build_index, resolve_key, validate_inputs)
    from protscape_cagnn.features.projection import (fit_transform, make_projection,  # type: ignore
                                                     xavier_target_std)
else:
    from .bags import Expect, FeatureBuildError, bag_means, build_index, resolve_key, validate_inputs
    from .projection import fit_transform, make_projection, xavier_target_std

#: Tolerances des post-conditions. Relative 1e-4 sur l'ecart-type : la moyenne est
#: stockee en float32 (erreur de l'ordre de 1e-7 en relatif par valeur) ; 1e-4 laisse
#: une marge honnete sans masquer une vraie erreur de repere (qui se chiffre en %).
STD_RTOL = 1e-4
#: Moyennes par colonne : 1e-6 en absolu, soit ~1e-4 de l'ecart-type cible (8,5e-3).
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
    ctx_names: List[str]      # TOUJOURS du texte, meme si cell_ids est entier (voir build_feature_set)
    seed: int
    n_nodes: int

    def save(self, out: str) -> None:
        """Ecrit les sorties du §7.5 plus ``ctx_names.txt``, ``shift.npy``, ``transform.json``."""
        # Tout le texte est prepare AVANT d'ecrire quoi que ce soit : un premier lancement reel
        # a plante a l'ecriture de ctx_names.txt (entiers) et laisse un dossier a moitie ecrit
        # (genes.txt et un ctx_names.txt vide). Une erreur de typage doit echouer ici, sans trace.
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
    """Tenseur torch (mmap) ou ndarray -> ndarray float32, sans importer torch ici."""
    if hasattr(x, "float") and hasattr(x, "numpy"):
        return x.float().numpy()
    return np.asarray(x, dtype=np.float32)


def build_feature_set(embeddings: Mapping[object, object], names: Mapping[object, Sequence[str]],
                      cell_ids: Sequence[object], dim: int = 100, n_nodes: int = 27671, seed: int = 0,
                      expect: Expect = Expect(), verbose: bool = False) -> FeatureSet:
    """Fonction pure : embeddings par contexte -> features projetees, centrees, mises a l'echelle.

    Pourquoi une fonction separee de ``main`` : elle se teste sur de petits
    tenseurs synthetiques, sans les 6,9 Go ni torch.
    """
    cell_ids = list(cell_ids)
    # Identifiants de contexte : ENTIERS dans la release, pas du texte. Ils servent de cles de
    # recherche tels quels (resolve_key essaie aussi la forme texte), et sont convertis en texte
    # UNE fois, ici, pour tout ce qui s'ecrit (ctx_names.txt). ctx_index, lui, est un indice de
    # POSITION dans cell_ids : il ne depend pas du type des noms.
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
    for ci, cid in enumerate(cell_ids):  # un contexte a la fois : le .pt est lu en mmap
        projected[rows[ci]:rows[ci + 1]] = _as_float32(emb_by[cid]) @ proj
        if verbose and ci % 50 == 0:
            print("  contexte %d/%d" % (ci, len(cell_ids)), flush=True)
    instances = projected[order]
    del projected

    target_std = xavier_target_std(n_nodes, dim)
    transform = fit_transform(bag_means(instances, offsets), target_std)
    transform.apply_inplace(instances)
    mean = bag_means(instances, offsets).astype(np.float32)  # DERIVEE des instances transformees

    std = float(mean.std(dtype=np.float64))
    colmax = float(np.abs(mean.mean(axis=0, dtype=np.float64)).max())
    if abs(std - target_std) > STD_RTOL * target_std:
        raise FeatureBuildError(f"ecart-type de la moyenne {std:.6f} != cible {target_std:.6f} (rtol {STD_RTOL})")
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
                    help="nombre de noeuds gene/protein de PrimeKG (echelle de Xavier)")
    ap.add_argument("--seed", type=int, default=0,
                    help="graine de la projection : fixe, partagee par tous les bras et toutes les graines")
    args = ap.parse_args(argv)

    import torch  # import tardif : le reste du module n'en a pas besoin

    # weights_only=True : un pickle est du code executable ; mmap=True : pas de 6,9 Go en RAM.
    blob = torch.load(args.emb, map_location="cpu", weights_only=True, mmap=True)
    cell_ids = list(blob["cell_ids"])
    print("contextes : %d" % len(cell_ids))
    fs = build_feature_set(blob["embeddings"], blob["protein_names"], cell_ids,
                           dim=args.dim, n_nodes=args.n_nodes, seed=args.seed, verbose=True)
    fs.save(args.out)

    sizes = np.diff(fs.offsets)
    print("genes %d | sac median %d, max %d, taille 1 : %d"
          % (len(fs.genes), int(np.median(sizes)), int(sizes.max()), int((sizes == 1).sum())))
    print("mean %s  ecart-type %.6f (cible %.6f)  facteur %.4f"
          % (fs.mean.shape, fs.mean.std(dtype=np.float64), fs.target_std, fs.scale))
    print("instances %s (%.0f Mo)" % (fs.instances.shape, fs.instances.nbytes / 1e6))
    print("ecrit dans %s" % args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
