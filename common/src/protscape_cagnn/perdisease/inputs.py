"""Magasin de vecteurs par gene, variantes d'entree, et sacs de medicaments.

UN MAGASIN, QUATRE VARIANTES, UN SEUL ``rows``
----------------------------------------------
Les instances de tous les genes cibles sont stockees UNE fois (``table``). Le sac d'un medicament = la concatenation
des sacs de ses genes cibles (sac PLAT, sans mise en commun a deux niveaux). Une variante ne copie rien : elle change soit
la table, soit la correspondance gene -> sac source.

* ``real``     : le gene ``g`` utilise son propre sac.
* ``permuted`` : le gene ``g`` utilise le sac COMPLET du gene ``perm[g]`` (meme schema que le bras B : derangement a un seul
  cycle, ``features/permutation.cyclic_derangement``). Les sacs sont deplaces en entier ; le multiensemble de vecteurs et le
  nombre de cibles par medicament sont conserves. La TAILLE de sac d'un medicament, elle, change (il recoit les sacs d'autres
  genes) : c'est inherent a une permutation entre genes de tailles differentes, et c'est mesure (``size_shift``).
* ``random``   : un vecteur gaussien FIXE par gene, repete sur toute la taille de son sac (tailles de sac conservees).
  Echelle : voir ci-dessous.

POURQUOI STANDARDISER
---------------------
Les entrees sont centrees-reduites par dimension (statistiques des instances reelles, sans etiquette) pour TOUTES les
variantes. Un temoin aleatoire « a l'echelle de Xavier » du graphe (ecart-type ~0,0085) n'aurait pas la meme echelle que ces
entrees : apres standardisation, N(0, 1) EST l'echelle des vecteurs reels, ce qui est la comparaison voulue. (Ecart assume par
rapport a la lettre de la demande ; sans effet sur le classement des variantes pour une tete lineaire/porte entrainee par Adam.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..features.permutation import cyclic_derangement


@dataclass
class GeneStore:
    genes: np.ndarray        # (G,) cles de genes (node_index)
    offsets: np.ndarray      # (G+1,) debut de chaque sac dans ``instances``
    instances: np.ndarray    # (N, D) float32, BRUTES
    mean: np.ndarray = None
    std: np.ndarray = None

    def standardize(self) -> "GeneStore":
        """Centre-reduit par dimension, par blocs (pas de copie float64 de 1,5 Go)."""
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
    """``name`` in {real, permuted, random}. ``drug_targets`` : cles de genes par medicament (toutes dans ``store.genes``)."""
    pos = {int(g): i for i, g in enumerate(store.genes)}
    G = len(store.genes)
    if name == "real":
        src, table = np.arange(G), store.instances
    elif name == "permuted":
        src, table = cyclic_derangement(G, seed), store.instances
    elif name == "random":
        vec = np.random.default_rng([seed, 7]).standard_normal((G, store.instances.shape[1])).astype(np.float32)
        table = vec
        src = np.arange(G)  # chaque instance du gene g pointe vers la ligne g : tailles de sac conservees, vecteur repete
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
    """``(x, offsets)`` pour les medicaments ``idx`` ; ``table_t`` : la table deja sur ``device``."""
    import torch
    rows = [v.bag_rows[int(i)] for i in idx]
    lens = np.asarray([len(r) for r in rows], dtype=np.int64)
    offs = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    ridx = torch.from_numpy(np.concatenate(rows)).to(device)
    return table_t[ridx], torch.from_numpy(offs).to(device)
