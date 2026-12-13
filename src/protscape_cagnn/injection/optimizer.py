"""Optimiseur de l'affinage avec les parametres d'ABMIL.

POURQUOI (§7.4, point 3) : le depot amont ne donne a l'optimiseur de
l'affinage que ``self.model.parameters()``. Si ABMIL n'y est pas ajoute, le
gradient arrive bien aux poids d'attention (``.grad`` non nul) mais aucun pas
ne les modifie : le bras E est alors indiscernable du bras D, sans aucune
erreur. ``tests/test_abmil_grad.py`` verifie que les poids bougent.
"""

from __future__ import annotations

from typing import Iterable

import torch


def build_finetune_optimizer(model_params: Iterable[torch.nn.Parameter],
                             abmil: torch.nn.Module, lr: float = 5e-4) -> torch.optim.Optimizer:
    """Adam sur ``model_params`` + ``abmil.parameters()`` (lr 5e-4, §6.6)."""
    params = list(model_params) + list(abmil.parameters())
    return torch.optim.Adam(params, lr=lr)
