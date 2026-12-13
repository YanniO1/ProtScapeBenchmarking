"""Places ProtScape features in the TxGNN graph and wires the attention at finetuning.

WHY WITHOUT TOUCHING ``txgnn/TxGNN.py``
---------------------------------------
This file carries a local patch that all recent results depend on
(§6.4); it is not modified. The attention is therefore wired from OUTSIDE:

* **Optimizer (§7.4, trap 3).** ``TxGNN.finetune`` builds its AdamW with
  ``self.model.parameters()``. By registering the ABMIL as a SUBMODULE of
  ``model.model`` (via ``BagInjector``), its parameters appear there without
  modifying anything. (Consequence to know: AdamW's weight decay, 0.01 by
  default, also applies to the attention.)
* **Recomputation at every iteration (§7.4, trap 2) and raw tensor (trap 1).**
  A ``forward_pre_hook`` on ``model.model`` recomputes the ABMIL output and
  writes it into ``G.nodes['gene/protein'].data['inp']`` BEFORE every full
  ``forward`` (finetuning and evaluations). It does not trigger during
  pretraining, which goes through ``forward_minibatch``.
* **Why a module-level hook and not a closure.** ``finetune`` keeps
  ``self.best_model = copy.deepcopy(self.model)`` and the final test is
  evaluated on that copy. A closure referencing the original ABMIL would
  evaluate the copy with the CURRENT attention weights instead of the best
  validation weights. The hook instead calls ``module.injector``: the deep
  copy carries its own injector.
* **Why ``G`` is not captured**: it is read from ``args[0]`` of the hook
  (the deep copy would otherwise duplicate the whole graph, 14 M edges).

The injector's buffers (bags, offsets, Xavier base) are non-persistent:
they enter neither ``state_dict`` nor ``model.pt``.
"""

from __future__ import annotations

import torch
from torch import nn

from .abmil import ABMIL
from .inject import write_inp
from .match import NTYPE

#: Offset of the attention's init seed, so it is not confused with the training seed.
_ABMIL_SEED_OFFSET = 10_000


def make_abmil(seed: int, dim: int = 100) -> ABMIL:
    """New ABMIL, initialised WITHOUT consuming the global generator.

    Why ``fork_rng``: arms D and E must have the same random stream as arm A
    for everything else (TxGNN weights, negatives, minibatch shuffling).
    Creating the ABMIL would shift that stream; it is therefore initialised in
    an isolated generator, restored afterwards.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_ABMIL_SEED_OFFSET + seed)
        return ABMIL(dim=dim)


def write_static(G, base: torch.Tensor, node_rows, features: torch.Tensor, ntype: str = NTYPE) -> torch.Tensor:
    """Frozen injection: writes ``features`` into the ``node_rows`` rows of ``base``, without gradient.

    Used for arms B and C, and for D/E BEFORE pretraining. Uncovered rows keep
    EXACTLY the values of ``base`` (the Xavier of the current seed, identical to
    that of arm A).
    """
    rows = torch.as_tensor(node_rows, dtype=torch.long, device=base.device)
    return write_inp(G, ntype, base, rows, features.detach().to(base.device, base.dtype))


class BagInjector(nn.Module):
    """ABMIL + bags: produces the features of the covered genes and writes them into ``G``."""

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
    """Pre-hook of ``HeteroRGCN.forward``: refreshes ``inp`` before every full pass."""
    module.injector(args[0])
    return None


def attach_trainable_attention(txgnn_model: nn.Module, abmil: ABMIL, instances, offsets, node_rows, base,
                               device, ntype: str = NTYPE) -> BagInjector:
    """Wires the attention onto ``model.model`` (the ``HeteroRGCN``), to be called AFTER pretraining.

    Why after: the pretraining log stays identical to arm A's
    (``#param: 1015000``), and the attention receives no gradient there anyway
    (§7.3).
    """
    inj = BagInjector(abmil, instances, offsets, node_rows, base, ntype).to(device)
    txgnn_model.add_module("injector", inj)
    txgnn_model.register_forward_pre_hook(_refresh_inp_hook, with_kwargs=True)
    return inj
