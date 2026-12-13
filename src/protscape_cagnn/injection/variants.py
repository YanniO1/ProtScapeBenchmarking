"""Features des bras exploratoires F (« constant ») et G (« ProtScape + hasard »).

STATUT : bras EXPLORATOIRES, decides APRES avoir vu les resultats des graines 1 a 3
(``docs/diagnostic-protscape.md``). Ils n'etaient pas dans le plan initial ; leur
resultat ne se presente pas comme une comparaison pre-enregistree.

Fonctions pures (torch), testables sans TxGNN.

BRAS F : un vecteur CONSTANT pour tous les ``gene/protein``
-----------------------------------------------------------
Question : le modele utilise-t-il les features autrement que comme identifiants ?
Si tous les genes ont le meme vecteur, plus rien ne les distingue a l'entree.

Le vecteur est la MOYENNE des Xavier de A (meme graine) sur tous les noeuds
``gene/protein``, MISE A L'ECHELLE (``rescale=True``) pour que sa valeur
quadratique moyenne par composante egale l'ecart-type du Xavier de A.
Pourquoi cette mise a l'echelle : la moyenne brute de 27 610 tirages
independants a un ecart-type 1/sqrt(27 610) = 0,6 % de celui d'un tirage ; les
entrees seraient quasi nulles et la premiere couche ne verrait plus qu'un
signal ~170 fois plus petit que dans tous les autres bras. On mesurerait alors
« entrees ecrasees » et non « pas d'identifiants ». ``rescale=False`` donne la
moyenne brute (non utilisee par defaut, pour qui voudrait la comparer).

BRAS G : (Xavier de A + ProtScape) / sqrt(2) sur les genes couverts
-------------------------------------------------------------------
Question : ProtScape aide-t-il quand on GARDE l'identification aleatoire ?

Choix de l'echelle ``1/sqrt(2)``. ``X`` (Xavier de A) et ``M`` (``mean.npy``) ont
deja chacun l'ecart-type cible ``s`` (``M`` a ete mis a l'echelle pour cela).
Pour deux variables de moyenne nulle et INDEPENDANTES, ``var(X+M) = 2 s^2`` : diviser
par ``sqrt(2)`` redonne ``s^2``. Les deux contributions ont ainsi le meme poids (50/50
en variance) et la premiere couche voit la meme echelle que dans A, B et C.
Hypothese sur laquelle repose ce calcul : ``X`` et ``M`` sont non correles ;
c'est vrai en pratique car ``X`` est tire au hasard independamment de ``M``,
mais l'identite n'est exacte qu'en esperance (l'ecart sur un jeu reel est borne par
le test, a 1 %). Un autre poids ``alpha`` (``X + alpha M``) changerait l'echelle
et doit etre re-normalise ; non essaye ici.

Les non couverts gardent EXACTEMENT le Xavier de A (meme somme de controle).
"""

from __future__ import annotations

import math

import torch


def constant_vector(base: torch.Tensor, rescale: bool = True) -> torch.Tensor:
    """Vecteur unique ``(d,)`` : moyenne des lignes de ``base`` (Xavier de A), a l'echelle de ``base``."""
    v = base.detach().double().mean(0)
    if rescale:
        rms = v.pow(2).mean().sqrt()
        if float(rms) == 0.0:
            raise ValueError("moyenne identiquement nulle : mise a l'echelle impossible")
        v = v * (base.detach().double().std() / rms)
    return v.to(base.dtype)


def mix_xavier_and_mean(xavier_rows: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """``(X + M) / sqrt(2)`` pour les genes couverts ; ``X`` = Xavier de A sur ces noeuds, ``M`` = ProtScape."""
    if xavier_rows.shape != mean.shape:
        raise ValueError(f"formes differentes : {tuple(xavier_rows.shape)} et {tuple(mean.shape)}")
    return (xavier_rows.detach() + mean.detach().to(xavier_rows.dtype)) / math.sqrt(2.0)
