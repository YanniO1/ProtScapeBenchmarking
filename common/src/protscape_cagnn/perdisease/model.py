"""Tete ABMIL a portes (att256, 8 tetes) pour UN medicament, et son temoin « moyenne ».

CE QUI EST REPRIS DE LA RELEASE ET CE QUI NE L'EST PAS
------------------------------------------------------
Le dossier de la release s'appelle ``abmil_..._gated_8_..._att256_..._cw1`` et son ``model_config.csv`` donne
``num_heads=8, att_hidden_dim=256, dropout=0, classifier_type=linear``. On reprend : attention A PORTES
(``tanh(V x) * sigmoid(U x)`` -> 256, puis ``w`` -> 8 tetes), softmax sur les instances d'un sac, une somme ponderee par tete,
un classifieur LINEAIRE vers un logit. Le detail des poids de la release (normalisation, projection de contexte) n'est PAS
reproduit : c'est un operateur de meme famille, pas les poids distribues (cf. ``CellAwareGNN/docs/abmil-options.md``).

COMMENT LES 8 TETES SONT COMBINEES : CONCATENATION
---------------------------------------------------
Les 8 vecteurs ponderes (un par tete) sont CONCATENES (8*D) puis envoyes au classifieur lineaire (8*D -> 1). La
release fait de meme (son classifieur lineaire a une entree de ``8 * 3072 + ...``). Contrairement a la moyenne des tetes
du bras D (``injection/abmil.py``), la concatenation laisse chaque tete porter sa propre direction de decision.

POURQUOI LE CALCUL EST FAIT SANS MATERIALISER LES 8 VECTEURS
-------------------------------------------------------------
Le classifieur est LINEAIRE : ``logit = sum_h c_h . (sum_i a_ih x_i) + b = sum_i sum_h a_ih (c_h . x_i) + b``. On calcule
donc d'abord les scores ``s_ih = c_h . x_i`` (N x 8) puis la somme ponderee : meme valeur, memoire N*8 au lieu de N*8*D
(avec D = 1536 et des sacs de plusieurs dizaines de milliers d'instances, la difference decide si ca tient sur le GPU).
``forward_explicit`` fait le calcul litteral et sert de reference aux tests.

LE TEMOIN « MOYENNE » EST LE MEME MODELE AVEC ``a_ih = 1/n``
-------------------------------------------------------------
Meme classifieur (meme taille, meme initialisation), memes V/U/w crees mais inutilises : la seule difference avec
l'ABMIL est la ponderation des instances. C'est ce qui fait que « ABMIL moins moyenne » mesure l'attention.

PIEGE DU BRAS D, GARDE ICI : aucun ``detach`` entre l'attention et le logit (test_perdisease : le gradient atteint V, U, w).
"""

from __future__ import annotations

import torch
from torch import nn

N_HEADS = 8
HIDDEN = 256


def segment_softmax(a: torch.Tensor, seg: torch.Tensor, n_bags: int) -> torch.Tensor:
    """Softmax sur les instances de chaque sac, par tete. ``a`` : (N, H) ; somme = 1 par (sac, tete)."""
    h = a.shape[1]
    idx = seg[:, None].expand(-1, h)
    m = torch.zeros(n_bags, h, dtype=a.dtype, device=a.device)
    m = m.scatter_reduce(0, idx, a.detach(), reduce="amax", include_self=False)  # maximum : stabilite seulement
    e = torch.exp(a - m[seg])
    denom = torch.zeros_like(m).index_add(0, seg, e)
    return e / denom[seg]


class BagClassifier(nn.Module):
    def __init__(self, dim: int, hidden: int = HIDDEN, n_heads: int = N_HEADS, uniform: bool = False):
        super().__init__()
        self.uniform, self.n_heads, self.dim = uniform, n_heads, dim
        self.V = nn.Linear(dim, hidden, bias=False)
        self.U = nn.Linear(dim, hidden, bias=False)
        self.w = nn.Linear(hidden, n_heads, bias=False)
        self.classifier = nn.Linear(n_heads * dim, 1)

    @staticmethod
    def _seg(offsets: torch.Tensor, device) -> torch.Tensor:
        counts = offsets[1:] - offsets[:-1]
        return torch.repeat_interleave(torch.arange(counts.numel(), device=device), counts)

    def attention(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Poids ``alpha`` (N, H), somme 1 par sac et par tete."""
        seg = self._seg(offsets, x.device)
        n_bags = offsets.numel() - 1
        if self.uniform:
            counts = (offsets[1:] - offsets[:-1]).to(x.dtype)
            return (1.0 / counts[seg])[:, None].expand(-1, self.n_heads)
        gate = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))
        return segment_softmax(self.w(gate), seg, n_bags)

    def forward(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Un logit par sac, forme ``(n_sacs,)``."""
        seg = self._seg(offsets, x.device)
        alpha = self.attention(x, offsets)                                  # (N, H)
        c = self.classifier.weight.view(self.n_heads, self.dim)             # (H, D)
        s = x @ c.t()                                                       # (N, H) : c_h . x_i
        out = torch.zeros(offsets.numel() - 1, dtype=x.dtype, device=x.device).index_add(0, seg, (alpha * s).sum(1))
        return out + self.classifier.bias

    def forward_explicit(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Version litterale (vecteurs de tete concatenes). Reference des tests ; trop gourmande en memoire pour l'entrainement."""
        seg = self._seg(offsets, x.device)
        alpha = self.attention(x, offsets)
        pooled = torch.zeros(offsets.numel() - 1, self.n_heads, self.dim, dtype=x.dtype, device=x.device)
        pooled = pooled.index_add(0, seg, alpha[:, :, None] * x[:, None, :])
        return self.classifier(pooled.flatten(1)).squeeze(1)
