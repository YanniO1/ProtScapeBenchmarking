"""Injection ENTRE les deux couches du HeteroRGCN (bras exploratoires J et K).

POURQUOI (etape 0, verifiee sur graphe jouet avec les vraies couches ``HeteroRGCNLayer`` : ``TxGNN/docs/arms-jk.md``)
-------------------------------------------------------------------------------------------------------------
``HeteroRGCNLayer.forward`` (``model.py:398``) n'a PAS de connexion a soi-meme : la sortie d'un noeud est la
moyenne des messages de ses VOISINS. Donc ``inp[v]`` n'atteint ``h2(u)`` que par une marche de longueur exactement
2 ``v -> a -> u``. Sur ``medicament D - gene cible g1 - PPI - g2`` sans autre chemin, perturber ``inp[g1]`` laisse
``h2(D)`` strictement inchange, perturber ``inp[g2]`` le change. Les bras B, C, D, G n'ont jamais donne a un
medicament le vecteur de SES propres genes cibles directement.

CE QUE FAIT CE MODULE
---------------------
Apres ``layer1`` et ``leaky_relu``, pour les noeuds ``gene/protein`` seulement :
``h1_gene <- h1_gene + P(z_gene)``, avec ``z`` GELE (moyenne ProtScape a 100 dim, rms 1 sur les couverts, 0 ailleurs)
et ``P = Linear(100, 100, bias=False)`` ENTRAINABLE en pre-entrainement ET en affinage.

COMMENT, SANS TOUCHER AU CODE AMONT (meme principe que ``attach.py``)
---------------------------------------------------------------------
* ``H1Injector`` est enregistre comme SOUS-MODULE de ``model.model.layer2`` et un ``forward_pre_hook`` de ``layer2``
  ajoute ``P(z)`` a l'entree de la couche 2, c'est-a-dire a ``leaky_relu(h1)`` (le dict que ``HeteroRGCN`` lui passe).
  - ``P`` est donc dans ``model.parameters()``, donc dans l'AdamW du pre-entrainement ET dans celui de ``finetune``
    (construits chacun a leur debut, apres l'attache).
  - Le hook ne referme rien : il lit ``module.h1_inject``. ``finetune`` garde ``best_model = deepcopy(model)`` et le
    test final est evalue sur cette copie : la copie utilise SON ``P`` (teste), pas celui de l'original.
  - ``P`` et ``z`` sont dans ``state_dict`` (``layer2.h1_inject.P.weight``, ``layer2.h1_inject.z``).
    ``load_pretrained`` strict ne sait pas les relire : l'evaluation par maladie n'est pas prise en charge (comme D, E).
* Plein graphe : ``layer2(G, h_dict)`` ; ``h_dict['gene/protein']`` est aligne sur les noeuds de ``G`` : ``z`` en entier.
* Mini-lots (pre-entrainement) : ``layer2(blocks[1], h_dict)`` ; les lignes de ``h_dict`` sont les noeuds SOURCE du
  bloc 1, dans l'ordre : on choisit ``z[NID d'origine]``, jamais par position locale.

ECHELLE DE P (calibree UNE fois)
--------------------------------
``rms(P z)`` est rendu egal a ``rms(h1_gene)`` sur les genes couverts, a l'initialisation (``h1`` = couche 1 de la graine
courante, Xavier de A, sur le graphe complet, en CPU). Les deux valeurs sont journalisees. Ni ``P`` ni sa
calibration ne consomment le generateur global : generateur dedie + ``fork_rng``. Les poids partages (couches,
decodeur, flux aleatoire) sont donc identiques dans A, J et K a graine egale.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import dgl
import torch
import torch.nn.functional as F
from torch import nn

from .match import NTYPE

#: decalage de la graine d'init de P (comme ``_ABMIL_SEED_OFFSET``) : ne pas la confondre avec la graine d'entrainement.
_H1_SEED_OFFSET = 20_000


def rms(x: torch.Tensor) -> float:
    """Valeur quadratique moyenne sur toutes les composantes."""
    return float(x.detach().double().pow(2).mean().sqrt())


def build_z(n_nodes: int, node_rows, mean_rows, dtype=torch.float32) -> torch.Tensor:
    """``z`` de forme ``(n_nodes, d)`` : ``mean_rows`` mis a rms 1 sur les couverts, 0 ailleurs.

    ``mean_rows`` : ``(m, d)``, ligne ``j`` pour le noeud ``node_rows[j]``. Pour K, c'est la moyenne PERMUTEE
    entre couverts (meme rms : la permutation ne change pas l'echelle).
    """
    m = torch.as_tensor(mean_rows).double()
    r = rms(m)
    if r == 0.0:
        raise ValueError("features identiquement nulles")
    z = torch.zeros(n_nodes, m.shape[1], dtype=dtype)
    z[torch.as_tensor(node_rows, dtype=torch.long)] = (m / r).to(dtype)
    return z


def h1_gene_rms(layer1: nn.Module, G, covered_rows, ntype: str = NTYPE) -> float:
    """rms de ``leaky_relu(layer1(G, inp))`` pour les genes couverts, au poids courant, en CPU.

    Copie profonde de la couche (aucun tirage aleatoire) ; ``G.local_scope`` pour ne laisser aucun
    champ ``Wh_*`` dans ``G``. Un seul passage plein graphe, sans gradient.
    """
    l1 = copy.deepcopy(layer1).cpu().eval()
    with torch.no_grad(), G.local_scope():
        feats = {nt: G.nodes[nt].data["inp"] for nt in G.ntypes}
        h = F.leaky_relu(l1(G, feats)[ntype])
    return rms(h[torch.as_tensor(covered_rows, dtype=torch.long)])


class H1Injector(nn.Module):
    """``P`` entrainable + ``z`` gele ; ``forward(h_dict, g)`` renvoie ``h_dict`` avec ``P(z)`` ajoute aux genes."""

    def __init__(self, z: torch.Tensor, p_weight: torch.Tensor, ntype: str = NTYPE):
        super().__init__()
        d = z.shape[1]
        if tuple(p_weight.shape) != (d, d):
            raise ValueError(f"P attendu {(d, d)}, recu {tuple(p_weight.shape)}")
        with torch.random.fork_rng(devices=[]):  # nn.Linear tire son init dans le generateur global : on l'isole
            self.P = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.P.weight.copy_(p_weight)
        self.ntype = ntype
        self.register_buffer("z", z.detach().clone())  # persistant : dans state_dict, donc sauve/relu avec le modele

    def forward(self, h_dict: Dict[str, torch.Tensor], g) -> Dict[str, torch.Tensor]:
        h = h_dict.get(self.ntype)
        if h is None:
            return h_dict
        if g.is_block:   # pre-entrainement : noeuds source du bloc, identifies par leur numero D'ORIGINE
            z = self.z[g.srcnodes[self.ntype].data[dgl.NID].to(self.z.device).long()]
        else:            # plein graphe : une ligne par noeud de G
            z = self.z
        if z.shape[0] != h.shape[0]:
            raise ValueError(f"{self.ntype} : {h.shape[0]} lignes dans h1 mais {z.shape[0]} dans z")
        out = dict(h_dict)
        out[self.ntype] = h + self.P(z.to(h.dtype))
        return out


def _h1_pre_hook(module, args):
    """Pre-hook de ``layer2`` : ``args = (G_ou_bloc, h_dict)``. Lit ``module.h1_inject`` (donc survit a ``deepcopy``)."""
    g, h_dict = args[0], args[1]
    return (g, module.h1_inject(h_dict, g)) + tuple(args[2:])


def initial_p_weight(seed: int, d: int = 100) -> torch.Tensor:
    """Poids initial de P, loi uniforme ``[-1/sqrt(d), 1/sqrt(d)]`` (echelle de ``nn.Linear``), generateur DEDIE."""
    g = torch.Generator().manual_seed(_H1_SEED_OFFSET + seed)
    b = 1.0 / math.sqrt(d)
    return (torch.rand(d, d, generator=g) * 2 - 1) * b


def calibrated_p_weight(seed: int, z: torch.Tensor, target_rms: float, covered_rows) -> Tuple[torch.Tensor, float, float]:
    """Poids de P tels que ``rms(P z) = target_rms`` sur les couverts. Renvoie ``(poids, rms_avant, facteur)``."""
    w0 = initial_p_weight(seed, z.shape[1])
    rows = torch.as_tensor(covered_rows, dtype=torch.long)
    before = rms(z[rows].float() @ w0.T)
    if before == 0.0:
        raise ValueError("P z identiquement nul : calibration impossible")
    factor = target_rms / before
    return w0 * factor, before, factor


def attach_h1_injection(txgnn_model: nn.Module, z: torch.Tensor, p_weight: torch.Tensor, device,
                        ntype: str = NTYPE) -> H1Injector:
    """Branche P et z sur ``model.model.layer2``. A appeler AVANT ``pretrain`` (P doit etre dans l'optimiseur des deux phases)."""
    layer2 = txgnn_model.layer2
    if hasattr(layer2, "h1_inject"):
        raise RuntimeError("h1_inject deja attache")
    inj = H1Injector(z, p_weight, ntype).to(device)
    layer2.add_module("h1_inject", inj)
    layer2.register_forward_pre_hook(_h1_pre_hook)
    return inj
