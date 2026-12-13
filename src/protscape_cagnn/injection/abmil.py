"""ABMIL (attention-based multiple-instance learning) pour reduire les sacs ProtScape.

POURQUOI ABMIL ET PAS LA MOYENNE (docs/00-contexte.md §7.2)
-----------------------------------------------------------
Un gene a un sac de 1 a 181 vecteurs (un par contexte cellulaire ou il est
present). Moyenner revient a importer ProtScape en ecartant ce que ses auteurs
designent comme leur apport principal : +9,4 points d'AUPRC pour l'attention
contre la moyenne, sur les memes embeddings geles (§2.1).

POURQUOI APRES LA PROJECTION ALEATOIRE (§7.2)
---------------------------------------------
ABMIL opere sur des vecteurs deja projetes de 1536 a 100 dimensions : les sacs
passent de 18,8 Go a 1,22 Go, donc resident sur le GPU alors que l'affinage
repasse 500 fois sur le graphe entier.

ARCHITECTURE : CE QUI EST ETABLI ET CE QUI NE L'EST PAS
-------------------------------------------------------
Etabli (§2.3) : tete ``att256``, 8 tetes d'attention, entree 100, soit
``100*256*2 + 256*8 = 53 248`` parametres (+5,2 % sur 1 015 000).
Choix de ce module, NON verifie contre les ``fold_*.pt`` de la release (leur
contenu reste a inspecter, §10 point 4 : 82 Mo chacun, plus que ne pese ABMIL
seul) : attention a portes (deux projections 100->256, une projection
256->8, toutes sans biais, ce qui retombe exactement sur 53 248), et moyenne
des 8 sorties de tete pour revenir a 100 dimensions. Ce n'est donc pas une
reproduction des poids distribues ; c'est un operateur de meme taille.

LES TROIS PIEGES D'IMPLEMENTATION (§7.4, recopies)
--------------------------------------------------
1. **``nn.Parameter(abmil(bags))`` detache le graphe de calcul.** Il faut
   assigner le tenseur brut :
   ``G.nodes['gene/protein'].data['inp'] = sortie_abmil``. La forme fautive est
   aussi celle que l'injection gelee exige, et les deux variantes ne different
   que d'un appel qui ne produit aucune erreur : son seul effet est de rendre
   l'attention inerte.
2. **Il faut recalculer la sortie d'ABMIL a chaque iteration**, puisque
   ``backward()`` libere le graphe.
3. **Il faut ajouter ``abmil.parameters()`` a l'optimiseur de l'affinage**, qui
   ne recoit aujourd'hui que ``self.model.parameters()``.

Aucun de ces trois pieges ne leve d'erreur a l'execution (le 2 en leve une
seulement si on reutilise la sortie ; le 1 et le 3 jamais) : un bras E qui les
subit tourne 31 heures et ressemble au bras D. Ils sont gardes par
``tests/test_abmil_grad.py`` et ``tests/test_no_detach.py``.

Le gradient n'atteint ABMIL qu'a l'affinage (§7.3) : le pre-entrainement lit
les features dans des blocs construits par 4 processus fils.
"""

from __future__ import annotations

import torch
from torch import nn

N_HEADS = 8
HIDDEN = 256
EXPECTED_N_PARAMS = 100 * HIDDEN * 2 + HIDDEN * N_HEADS  # 53 248, §2.3


class ABMIL(nn.Module):
    """Attention a portes sur des sacs irreguliers au format offsets/instances.

    Pourquoi ``(instances, offsets)`` et non un tenseur dense : aucun gene n'a
    les 207 contextes et la taille de sac va de 1 a 181 (§2.1). Un tenseur dense
    (14782, 207, d) serait a la fois enorme et faux (il inventerait des
    instances absentes). Le format est celui de ``build_features.py`` (§7.5) :
    ``offsets`` a ``n_sacs + 1`` entrees, cumul des tailles de sac.
    """

    def __init__(self, dim: int = 100, hidden: int = HIDDEN, n_heads: int = N_HEADS):
        super().__init__()
        # Sans biais : c'est ce qui donne exactement 53 248 parametres (§2.3).
        self.V = nn.Linear(dim, hidden, bias=False)
        self.U = nn.Linear(dim, hidden, bias=False)
        self.w = nn.Linear(hidden, n_heads, bias=False)

    def forward(self, instances: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Renvoie un vecteur par sac, forme ``(n_sacs, dim)``.

        Pourquoi un softmax par segment fait main : le softmax doit normaliser
        *dans chaque sac*, pas sur toutes les instances. Pourquoi
        ``m.detach()`` : le softmax est invariant par translation, le maximum
        ne sert qu'a la stabilite numerique et n'a pas a porter de gradient.
        """
        counts = offsets[1:] - offsets[:-1]
        n_bags = counts.numel()
        seg = torch.repeat_interleave(torch.arange(n_bags, device=instances.device), counts)

        gate = torch.tanh(self.V(instances)) * torch.sigmoid(self.U(instances))
        a = self.w(gate)                                    # (N, H)
        h = a.shape[1]

        idx = seg[:, None].expand(-1, h)
        m = torch.zeros(n_bags, h, dtype=a.dtype, device=a.device)
        m = m.scatter_reduce(0, idx, a.detach(), reduce="amax", include_self=False)
        e = torch.exp(a - m[seg])
        denom = torch.zeros_like(m).index_add(0, seg, e)
        alpha = e / denom[seg]                              # (N, H), somme 1 par sac et par tete

        weighted = alpha[:, :, None] * instances[:, None, :]  # (N, H, D)
        out = torch.zeros(n_bags, h, instances.shape[1], dtype=a.dtype, device=a.device)
        out = out.index_add(0, seg, weighted)
        return out.mean(dim=1)                              # moyenne des tetes -> (n_sacs, D)
