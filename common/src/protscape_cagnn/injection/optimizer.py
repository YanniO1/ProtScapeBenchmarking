"""Finetuning optimizer with the ABMIL parameters.

WHY (§7.4, point 3): the upstream repository gives the finetuning optimizer
only ``self.model.parameters()``. If ABMIL is not added to it, the
gradient does reach the attention weights (``.grad`` non-zero) but no step
modifies them: arm E is then indistinguishable from arm D, with no
error at all. ``tests/test_abmil_grad.py`` checks that the weights move.
"""

from __future__ import annotations

from typing import Iterable

import torch


def build_finetune_optimizer(model_params: Iterable[torch.nn.Parameter],
                             abmil: torch.nn.Module, lr: float = 5e-4) -> torch.optim.Optimizer:
    """Adam over ``model_params`` + ``abmil.parameters()`` (lr 5e-4, §6.6)."""
    params = list(model_params) + list(abmil.parameters())
    return torch.optim.Adam(params, lr=lr)
