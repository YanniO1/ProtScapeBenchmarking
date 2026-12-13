"""Projection aleatoire 1536 -> 100, centrage et remise a l'echelle Xavier.

POURQUOI UNE PROJECTION ALEATOIRE (docs/00-contexte.md §7.1)
-----------------------------------------------------------
ProtScape livre du 1 536 dimensions ; TxGNN attend du 100 (``n_inp``). La voie
retenue est une projection gaussienne fixe, normalisee par ``sqrt(dim_out)``
pour preserver les normes en esperance (Johnson-Lindenstrauss). La graine est
FIXE et partagee par tous les bras et toutes les graines d'entrainement : la
projection n'est pas un facteur experimental, elle ne doit pas varier.

POURQUOI UNE SEULE TRANSFORMATION POUR LES INSTANCES ET LA MOYENNE
------------------------------------------------------------------
Les bras C (moyenne) et D (attention) doivent etre dans le MEME repere, sinon
leur contraste melange l'effet de l'attention et celui d'un decalage par
dimension. La transformation (projection, centrage, echelle) est donc definie
UNE fois, puis appliquee aux instances ; la moyenne est ensuite DERIVEE des
instances transformees (voir ``bags.bag_means``).

Une version anterieure (``TxGNN/legacy/cluster/build_features.py``) mettait a
l'echelle les instances et la moyenne, puis ne centrait QUE la moyenne, et
apres la mise a l'echelle : l'ecart-type final de la moyenne etait alors
inferieur a la cible des que les moyennes par colonne n'etaient pas nulles, et
les instances restaient decalees par rapport a la moyenne.

POURQUOI LE CENTRAGE ET L'ECHELLE SE CALCULENT SUR LES MOYENNES PAR GENE
-----------------------------------------------------------------------
La cible est « l'ecart-type de la moyenne par gene vaut celui du Xavier du
type visé » (§2.3, §7.1). La transformation est affine, ``T(x) = (x - shift) *
scale``, donc la moyenne des instances transformees est ``T`` de la moyenne :
choisir ``shift`` = moyenne par colonne des moyennes par gene rend la moyenne
derivee exactement centree, et ``scale = cible / ecart-type`` lui donne
exactement l'ecart-type cible. Les INSTANCES, elles, ont un ecart-type plus
grand que la cible (la moyenne d'un sac reduit la variance) : c'est voulu, la
meme transformation s'applique aux deux.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def make_projection(dim_in: int, dim_out: int, seed: int) -> np.ndarray:
    """Matrice ``(dim_in, dim_out)`` float32, entrees N(0, 1/dim_out).

    Pourquoi ``default_rng(seed)`` puis ``standard_normal`` puis ``/ sqrt(dim_out)`` :
    c'est exactement la construction du §7.1 et de la version anterieure, donc
    la meme graine redonne la meme matrice.
    """
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((dim_in, dim_out)).astype(np.float32)
    proj /= np.sqrt(dim_out)
    return proj


def xavier_target_std(n_nodes: int, dim: int) -> float:
    """Ecart-type de ``xavier_uniform_`` sur ``(n_nodes, dim)`` (§2.3).

    ``fan_in = dim``, ``fan_out = n_nodes``, ``bound = sqrt(6 / (dim + n_nodes))``,
    ecart-type = ``bound / sqrt(3)``. Pour ``gene/protein`` (27 671 noeuds, 100
    dimensions) : environ 0,008486. L'echelle depend du nombre de noeuds du
    type parce que ``fan_out`` les compte : toute injection doit reproduire
    l'echelle du type VISE, sinon la propagation est desequilibree.
    """
    bound = np.sqrt(6.0 / (dim + n_nodes))
    return float(bound / np.sqrt(3.0))


@dataclass(frozen=True)
class AffineTransform:
    """``T(x) = (x - shift) * scale``, appliquee a l'identique partout."""

    shift: np.ndarray  # (dim,) float32
    scale: float

    def apply_inplace(self, x: np.ndarray) -> np.ndarray:
        """Transforme ``x`` (float32) en place, sans copie : les instances pesent ~450 Mo."""
        x -= self.shift.astype(np.float32)
        x *= np.float32(self.scale)
        return x

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Version hors place, pour les tests et les petits tableaux."""
        return self.apply_inplace(np.array(x, dtype=np.float32, copy=True))


def fit_transform(bag_means_raw: np.ndarray, target_std: float) -> AffineTransform:
    """Choisit ``shift`` et ``scale`` pour que la moyenne derivee soit centree et d'ecart-type cible.

    ``bag_means_raw`` : moyennes par gene des instances projetees MAIS non
    transformees, ``(n_genes, dim)``. Calculs en float64 : l'ecart-type se
    calcule sur ~1,5 M de valeurs, et l'on veut que la seule erreur residuelle
    soit celle du stockage final en float32.
    """
    m = np.asarray(bag_means_raw, dtype=np.float64)
    shift = m.mean(axis=0)
    std = float((m - shift).std())
    if not std > 0.0:
        raise ValueError("ecart-type nul des moyennes par gene : impossible de mettre a l'echelle")
    return AffineTransform(shift=shift.astype(np.float32), scale=target_std / std)
