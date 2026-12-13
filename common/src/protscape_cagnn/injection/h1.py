"""Injection BETWEEN the two layers of the HeteroRGCN (exploratory arms J and K).

WHY (step 0, checked on a toy graph with the real ``HeteroRGCNLayer`` layers: ``TxGNN/docs/arms-jk.md``)
----------------------------------------------------------------------------------------------------
``HeteroRGCNLayer.forward`` (``model.py:398``) has NO self-connection: a node's output is the
mean of its NEIGHBOURS' messages. So ``inp[v]`` reaches ``h2(u)`` only through a walk of length exactly
2, ``v -> a -> u``. On ``drug D - target gene g1 - PPI - g2`` with no other path, perturbing ``inp[g1]`` leaves
``h2(D)`` strictly unchanged, perturbing ``inp[g2]`` changes it. Arms B, C, D, G never gave a
drug the vector of ITS OWN target genes directly.

WHAT THIS MODULE DOES
----------------------
After ``layer1`` and ``leaky_relu``, for ``gene/protein`` nodes only:
``h1_gene <- h1_gene + P(z_gene)``, with ``z`` FROZEN (100-d ProtScape mean, rms 1 on the covered genes, 0 elsewhere)
and ``P = Linear(100, 100, bias=False)`` TRAINABLE during pretraining AND finetuning.

HOW, WITHOUT TOUCHING THE UPSTREAM CODE (same principle as ``attach.py``)
---------------------------------------------------------------------------
* ``H1Injector`` is registered as a SUBMODULE of ``model.model.layer2`` and a ``forward_pre_hook`` of ``layer2``
  adds ``P(z)`` to the input of layer 2, i.e. to ``leaky_relu(h1)`` (the dict ``HeteroRGCN`` passes it).
  - ``P`` is therefore in ``model.parameters()``, hence in the pretraining AdamW AND in the finetune one
    (each built at its start, after attaching).
  - The hook closes over nothing: it reads ``module.h1_inject``. ``finetune`` keeps ``best_model = deepcopy(model)`` and the
    final test is evaluated on that copy: the copy uses ITS OWN ``P`` (tested), not the original's.
  - ``P`` and ``z`` are in ``state_dict`` (``layer2.h1_inject.P.weight``, ``layer2.h1_inject.z``).
    Strict ``load_pretrained`` cannot read them back: per-disease evaluation is not supported (as for D, E).
* Full graph: ``layer2(G, h_dict)``; ``h_dict['gene/protein']`` is aligned on the nodes of ``G``: ``z`` in full.
* Minibatches (pretraining): ``layer2(blocks[1], h_dict)``; the rows of ``h_dict`` are the SOURCE nodes of
  block 1, in order: ``z[original NID]`` is chosen, never by local position.

SCALE OF P (calibrated ONCE)
----------------------------
``rms(P z)`` is made equal to ``rms(h1_gene)`` on the covered genes, at initialisation (``h1`` = layer 1 of the current
seed, Xavier of A, on the full graph, on CPU). Both values are logged. Neither ``P`` nor its
calibration consumes the global generator: dedicated generator + ``fork_rng``. The shared weights (layers,
decoder, random stream) are therefore identical in A, J and K at equal seed.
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

#: offset of P's init seed (like ``_ABMIL_SEED_OFFSET``): not to be confused with the training seed.
_H1_SEED_OFFSET = 20_000


def rms(x: torch.Tensor) -> float:
    """Root mean square over all components."""
    return float(x.detach().double().pow(2).mean().sqrt())


def build_z(n_nodes: int, node_rows, mean_rows, dtype=torch.float32) -> torch.Tensor:
    """``z`` of shape ``(n_nodes, d)``: ``mean_rows`` rescaled to rms 1 on the covered genes, 0 elsewhere.

    ``mean_rows``: ``(m, d)``, row ``j`` for node ``node_rows[j]``. For K, it is the mean PERMUTED
    among the covered genes (same rms: the permutation does not change the scale).
    """
    m = torch.as_tensor(mean_rows).double()
    r = rms(m)
    if r == 0.0:
        raise ValueError("features identiquement nulles")
    z = torch.zeros(n_nodes, m.shape[1], dtype=dtype)
    z[torch.as_tensor(node_rows, dtype=torch.long)] = (m / r).to(dtype)
    return z


def h1_gene_rms(layer1: nn.Module, G, covered_rows, ntype: str = NTYPE) -> float:
    """rms of ``leaky_relu(layer1(G, inp))`` for the covered genes, at the current weights, on CPU.

    Deep copy of the layer (no random draw); ``G.local_scope`` to leave no
    ``Wh_*`` field in ``G``. A single full-graph pass, without gradient.
    """
    l1 = copy.deepcopy(layer1).cpu().eval()
    with torch.no_grad(), G.local_scope():
        feats = {nt: G.nodes[nt].data["inp"] for nt in G.ntypes}
        h = F.leaky_relu(l1(G, feats)[ntype])
    return rms(h[torch.as_tensor(covered_rows, dtype=torch.long)])


class H1Injector(nn.Module):
    """Trainable ``P`` + frozen ``z``; ``forward(h_dict, g)`` returns ``h_dict`` with ``P(z)`` added for the genes."""

    def __init__(self, z: torch.Tensor, p_weight: torch.Tensor, ntype: str = NTYPE):
        super().__init__()
        d = z.shape[1]
        if tuple(p_weight.shape) != (d, d):
            raise ValueError(f"P attendu {(d, d)}, recu {tuple(p_weight.shape)}")
        with torch.random.fork_rng(devices=[]):  # nn.Linear draws its init from the global generator: isolate it
            self.P = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.P.weight.copy_(p_weight)
        self.ntype = ntype
        self.register_buffer("z", z.detach().clone())  # persistent: in state_dict, so saved/reloaded with the model

    def forward(self, h_dict: Dict[str, torch.Tensor], g) -> Dict[str, torch.Tensor]:
        h = h_dict.get(self.ntype)
        if h is None:
            return h_dict
        if g.is_block:   # pretraining: source nodes of the block, identified by their ORIGINAL number
            z = self.z[g.srcnodes[self.ntype].data[dgl.NID].to(self.z.device).long()]
        else:            # full graph: one row per node of G
            z = self.z
        if z.shape[0] != h.shape[0]:
            raise ValueError(f"{self.ntype}: {h.shape[0]} rows in h1 but {z.shape[0]} in z")
        out = dict(h_dict)
        out[self.ntype] = h + self.P(z.to(h.dtype))
        return out


def _h1_pre_hook(module, args):
    """Pre-hook of ``layer2``: ``args = (G_or_block, h_dict)``. Reads ``module.h1_inject`` (so it survives ``deepcopy``)."""
    g, h_dict = args[0], args[1]
    return (g, module.h1_inject(h_dict, g)) + tuple(args[2:])


def initial_p_weight(seed: int, d: int = 100) -> torch.Tensor:
    """Initial weight of P, uniform law ``[-1/sqrt(d), 1/sqrt(d)]`` (``nn.Linear``'s scale), DEDICATED generator."""
    g = torch.Generator().manual_seed(_H1_SEED_OFFSET + seed)
    b = 1.0 / math.sqrt(d)
    return (torch.rand(d, d, generator=g) * 2 - 1) * b


def calibrated_p_weight(seed: int, z: torch.Tensor, target_rms: float, covered_rows) -> Tuple[torch.Tensor, float, float]:
    """Weights of P such that ``rms(P z) = target_rms`` on the covered genes. Returns ``(weights, rms_before, factor)``."""
    w0 = initial_p_weight(seed, z.shape[1])
    rows = torch.as_tensor(covered_rows, dtype=torch.long)
    before = rms(z[rows].float() @ w0.T)
    if before == 0.0:
        raise ValueError("P z is identically zero: calibration impossible")
    factor = target_rms / before
    return w0 * factor, before, factor


def attach_h1_injection(txgnn_model: nn.Module, z: torch.Tensor, p_weight: torch.Tensor, device,
                        ntype: str = NTYPE) -> H1Injector:
    """Wires P and z onto ``model.model.layer2``. To be called BEFORE ``pretrain`` (P must be in the optimizer of both phases)."""
    layer2 = txgnn_model.layer2
    if hasattr(layer2, "h1_inject"):
        raise RuntimeError("h1_inject already attached")
    inj = H1Injector(z, p_weight, ntype).to(device)
    layer2.add_module("h1_inject", inj)
    layer2.register_forward_pre_hook(_h1_pre_hook)
    return inj
