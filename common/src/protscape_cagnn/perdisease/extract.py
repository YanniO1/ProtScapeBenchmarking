"""Extraction des sacs 1536-d (brut ProtScape) et 100-d (features projetees) pour un ensemble de genes.

OU SONT LES FICHIERS (verifie)
------------------------------
* PRIMAIRE, 1536-d : ``$CAGNN_BASE/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/
  protein_embeddings.pt`` (6,9 Go ; chemin donne a ``features/build.py``). Dictionnaire ``embeddings`` : 207 tenseurs
  float32 (un par contexte, forme ``(n_proteines_du_contexte, 1536)``, ex. 6578 x 1536), ``protein_names`` (symboles, memes lignes),
  ``cell_ids`` (entiers). 1 118 253 instances au total, soit 6,87 Go. Lu en ``mmap`` avec ``weights_only=True`` : seules les
  lignes demandees sont chargees.
* SECONDAIRE, 100-d : ``$CAGNN_ROOT/features/`` (``instances.npy`` 447 Mo, ``offsets.npy``, ``genes.txt``, ...), les
  memes vecteurs apres projection aleatoire, centrage et echelle (``features/projection.py``).

POURQUOI LES DEUX SORTIES SONT ALIGNEES INSTANCE PAR INSTANCE
-------------------------------------------------------------
Meme ordre que ``features/bags.build_index`` : genes tries par point de code, puis contextes dans l'ordre de ``cell_ids``.
``ctx_index`` des deux sources est compare : un desalignement leve une erreur plutot que d'entrainer sur des vecteurs
decales. Seuls les genes demandes sont lus : c'est ce qui fait tenir le primaire en memoire.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ..features.bags import FeatureBuildError
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[5])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)


def plan_rows(names: Mapping[object, Sequence[str]], cell_ids: Sequence[object], wanted: Sequence[str]):
    """``(genes, offsets, ctx_pos, src_row)`` : pour chaque instance finale (gene-major), son contexte et sa ligne dans ce contexte."""
    wanted_arr = np.asarray(sorted(set(wanted)), dtype=str)
    sym_l, ci_l, row_l = [], [], []
    for ci, cid in enumerate(cell_ids):
        arr = np.asarray(list(names[cid]), dtype=str)
        rows = np.flatnonzero(np.isin(arr, wanted_arr))
        sym_l.append(arr[rows]); ci_l.append(np.full(len(rows), ci, dtype=np.int32)); row_l.append(rows)
    sym, ci, row = np.concatenate(sym_l), np.concatenate(ci_l), np.concatenate(row_l)
    genes, inv = np.unique(sym, return_inverse=True)
    order = np.lexsort((ci, inv.ravel()))
    sizes = np.bincount(inv.ravel(), minlength=len(genes))
    offsets = np.zeros(len(genes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    return genes.tolist(), offsets, ci[order], row[order]


def read_1536(embeddings: Mapping[object, object], cell_ids: Sequence[object], ctx_pos: np.ndarray, src_row: np.ndarray,
              dim: int = 1536) -> np.ndarray:
    """Lit les lignes planifiees, un contexte a la fois (le ``.pt`` est en mmap)."""
    import torch
    out = np.empty((len(ctx_pos), dim), dtype=np.float32)
    for ci, cid in enumerate(cell_ids):
        p = np.flatnonzero(ctx_pos == ci)
        if len(p):
            t = embeddings[cid]
            out[p] = t[torch.from_numpy(src_row[p].astype(np.int64))].float().numpy()
    return out


def read_100(feat, genes: Sequence[str], offsets: np.ndarray, ctx_pos: np.ndarray) -> np.ndarray:
    """Instances 100-d des memes genes, dans le meme ordre ; verifie que les contextes coincident."""
    gi = {g: i for i, g in enumerate(feat.genes)}
    chunks, ctx = [], []
    for g in genes:
        if g not in gi:
            raise FeatureBuildError(f"gene {g!r} absent des features 100-d")
        a, b = feat.offsets[gi[g]], feat.offsets[gi[g] + 1]
        chunks.append(np.asarray(feat.instances[a:b])); ctx.append(feat.ctx_index[a:b])
    if not np.array_equal(np.concatenate(ctx), ctx_pos):
        raise FeatureBuildError("contextes des features 100-d differents de ceux du 1536-d : desalignement")
    return np.concatenate(chunks).astype(np.float32)
