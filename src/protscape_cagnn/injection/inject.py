"""Ecriture des features ProtScape dans le graphe (``G.nodes[...].data['inp']``).

POURQUOI CETTE FONCTION EST UNE LIGNE ENTOURÉE DE JUSTIFICATION
---------------------------------------------------------------
L'affinage lit les features par acces direct au tenseur
``G.nodes[ntype].data['inp']`` (§7.3). Pour que le gradient de la perte
medicament-maladie remonte jusqu'aux poids d'attention, il faut y deposer le
**tenseur brut** issu d'ABMIL, qui garde son historique de calcul. Le piege
(§7.4, point 1) : ``nn.Parameter(abmil(bags))`` cree une nouvelle feuille et
coupe ce lien sans lever d'erreur. Ce module n'utilise donc jamais
``nn.Parameter`` ; ``tests/test_no_detach.py`` le verifie sur tout ``src/``.
"""

from __future__ import annotations

import torch


def write_inp(G, ntype: str, base: torch.Tensor, rows: torch.Tensor,
              abmil_out: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Depose ``scale * abmil_out`` aux lignes ``rows`` de ``base`` et l'ecrit dans ``G``.

    Pourquoi ``index_copy`` hors-place : ecrire en place dans ``base`` (feuille
    gelee, ``requires_grad=False``) rendrait l'operation impossible ou
    silencieusement hors graphe. Hors-place, le resultat reste relie a
    ``abmil_out`` donc aux poids ABMIL.

    Pourquoi ``base`` est conserve pour les noeuds hors ProtScape : 12 828
    noeuds ``gene/protein`` gardent leur Xavier, la partition reste identique
    entre les bras B, C et D (§8).

    Pourquoi ``scale`` : la remise a l'echelle Xavier du type vise (§7.1) est
    un facteur scalaire ; il multiplie sans couper le graphe.

    A appeler **a chaque iteration** (§7.4, point 2) : ``backward()`` libere le
    graphe, une sortie reutilisee d'une iteration a l'autre leve une erreur.
    """
    inp = base.index_copy(0, rows, scale * abmil_out)
    G.nodes[ntype].data["inp"] = inp  # tenseur brut : JAMAIS nn.Parameter (§7.4, 1)
    return inp
