"""Pose des features ProtScape dans le graphe TxGNN et branchement de l'attention a l'affinage.

POURQUOI SANS TOUCHER A ``txgnn/TxGNN.py``
------------------------------------------
Ce fichier porte un correctif local dont dependent tous les resultats recents
(§6.4) ; on ne le modifie pas. L'attention est donc branchee de l'EXTERIEUR :

* **Optimiseur (§7.4, piege 3).** ``TxGNN.finetune`` construit son AdamW avec
  ``self.model.parameters()``. En enregistrant l'ABMIL comme SOUS-MODULE de
  ``model.model`` (via ``BagInjector``), ses parametres y figurent sans rien
  modifier. (Consequence a connaitre : le weight decay d'AdamW, 0,01 par defaut,
  s'applique aussi a l'attention.)
* **Recalcul a chaque iteration (§7.4, piege 2) et tenseur brut (piege 1).** Un
  ``forward_pre_hook`` sur ``model.model`` recalcule la sortie d'ABMIL et l'ecrit
  dans ``G.nodes['gene/protein'].data['inp']`` AVANT chaque ``forward`` complet
  (affinage et evaluations). Il ne se declenche pas pendant le pre-entrainement,
  qui passe par ``forward_minibatch``.
* **Pourquoi un hook de niveau module et non une fermeture.** ``finetune`` garde
  ``self.best_model = copy.deepcopy(self.model)`` et le test final est evalue
  sur cette copie. Une fermeture referencant l'ABMIL d'origine ferait evaluer la
  copie avec les poids COURANTS de l'attention au lieu des poids de meilleure
  validation. Le hook, lui, appelle ``module.injector`` : la copie profonde
  embarque son propre injecteur.
* **Pourquoi ``G`` n'est pas capture** : il est lu dans ``args[0]`` du hook (la
  copie profonde dupliquerait sinon le graphe entier, 14 M d'aretes).

Les tampons de l'injecteur (sacs, offsets, base Xavier) sont non persistants :
ils n'entrent ni dans ``state_dict`` ni dans ``model.pt``.
"""

from __future__ import annotations

import torch
from torch import nn

from .abmil import ABMIL
from .inject import write_inp
from .match import NTYPE

#: Decalage de la graine d'init de l'attention, pour ne pas la confondre avec la graine d'entrainement.
_ABMIL_SEED_OFFSET = 10_000


def make_abmil(seed: int, dim: int = 100) -> ABMIL:
    """ABMIL neuf, initialise SANS consommer le generateur global.

    Pourquoi ``fork_rng`` : les bras D et E doivent avoir le meme flux
    aleatoire que le bras A pour tout le reste (poids de TxGNN, negatifs,
    melange des mini-lots). Creer l'ABMIL decalerait ce flux ; on l'initialise
    donc dans un generateur isole, restaure ensuite.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_ABMIL_SEED_OFFSET + seed)
        return ABMIL(dim=dim)


def write_static(G, base: torch.Tensor, node_rows, features: torch.Tensor, ntype: str = NTYPE) -> torch.Tensor:
    """Injection gelee : ecrit ``features`` aux lignes ``node_rows`` de ``base``, sans gradient.

    Utilisee pour les bras B et C, et pour D/E AVANT le pre-entrainement. Les
    lignes non couvertes gardent EXACTEMENT les valeurs de ``base`` (le Xavier de
    la graine courante, identique a celui du bras A).
    """
    rows = torch.as_tensor(node_rows, dtype=torch.long, device=base.device)
    return write_inp(G, ntype, base, rows, features.detach().to(base.device, base.dtype))


class BagInjector(nn.Module):
    """ABMIL + sacs : produit les features des genes couverts et les ecrit dans ``G``."""

    def __init__(self, abmil: ABMIL, instances, offsets, node_rows, base, ntype: str = NTYPE):
        super().__init__()
        self.abmil = abmil
        self.ntype = ntype
        for name, t in (("instances", instances), ("offsets", offsets), ("node_rows", node_rows), ("base", base)):
            self.register_buffer(name, torch.as_tensor(t), persistent=False)

    def forward(self, G):
        # tenseur brut, jamais nn.Parameter (§7.4, piege 1) ; recalcule a chaque appel (piege 2)
        return write_inp(G, self.ntype, self.base, self.node_rows.long(), self.abmil(self.instances, self.offsets))


def _refresh_inp_hook(module, args, kwargs):
    """Pre-hook de ``HeteroRGCN.forward`` : rafraichit ``inp`` avant chaque passage complet."""
    module.injector(args[0])
    return None


def attach_trainable_attention(txgnn_model: nn.Module, abmil: ABMIL, instances, offsets, node_rows, base,
                               device, ntype: str = NTYPE) -> BagInjector:
    """Branche l'attention sur ``model.model`` (le ``HeteroRGCN``), a appeler APRES le pre-entrainement.

    Pourquoi apres : le journal du pre-entrainement reste identique a celui du
    bras A (``#param: 1015000``), et l'attention n'y recoit de toute facon aucun
    gradient (§7.3).
    """
    inj = BagInjector(abmil, instances, offsets, node_rows, base, ntype).to(device)
    txgnn_model.add_module("injector", inj)
    txgnn_model.register_forward_pre_hook(_refresh_inp_hook, with_kwargs=True)
    return inj
