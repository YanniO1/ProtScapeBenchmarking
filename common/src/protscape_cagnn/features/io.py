"""Relecture du dossier ecrit par ``features/build.py``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class LoadedFeatures:
    genes: List[str]
    offsets: np.ndarray
    instances: np.ndarray
    ctx_index: np.ndarray
    mean: np.ndarray
    ctx_names: Optional[List[str]] = None  # lu si ctx_names.txt existe ; indice = valeur de ctx_index


def load_feature_dir(path: str) -> LoadedFeatures:
    """Charge les sorties de ``build.py``.

    Pourquoi ``allow_pickle=False`` : ce sont des tableaux numeriques ; un
    ``.npy`` qui exigerait un pickle serait du code executable, et on refuse
    (meme raison que ``weights_only=True`` pour le ``.pt`` de la release).
    """
    with open(os.path.join(path, "genes.txt")) as fh:
        genes = fh.read().split("\n")
    if genes and genes[-1] == "":
        genes.pop()
    ld = lambda n: np.load(os.path.join(path, n), allow_pickle=False)  # noqa: E731
    f = LoadedFeatures(genes, ld("offsets.npy"), ld("instances.npy"), ld("ctx_index.npy"), ld("mean.npy"))
    names_path = os.path.join(path, "ctx_names.txt")
    if os.path.exists(names_path):
        with open(names_path) as fh:
            f.ctx_names = [line for line in fh.read().split("\n") if line != ""]
        if f.ctx_index.size and int(f.ctx_index.max()) >= len(f.ctx_names):
            raise ValueError("ctx_index depasse le nombre de noms de contextes (ctx_names.txt)")
    if len(f.genes) != f.mean.shape[0] or len(f.genes) + 1 != len(f.offsets) or int(f.offsets[-1]) != f.instances.shape[0]:
        raise ValueError("dossier de features incoherent (genes / offsets / instances / mean)")
    return f
