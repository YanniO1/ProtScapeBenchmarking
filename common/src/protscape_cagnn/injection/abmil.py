"""ABMIL (attention-based multiple-instance learning) to reduce the ProtScape bags.

WHY ABMIL AND NOT THE MEAN (docs/00-contexte.md §7.2)
-----------------------------------------------------
A gene has a bag of 1 to 181 vectors (one per cell context in which it is
present). Averaging amounts to importing ProtScape while discarding what its
authors point to as their main contribution: +9.4 AUPRC points for attention
against the mean, on the same frozen embeddings (§2.1).

WHY AFTER THE RANDOM PROJECTION (§7.2)
--------------------------------------
ABMIL works on vectors already projected from 1536 to 100 dimensions: the bags
go from 18.8 GB to 1.22 GB, so they stay on the GPU while finetuning goes over
the whole graph 500 times.

ARCHITECTURE: WHAT IS ESTABLISHED AND WHAT IS NOT
-------------------------------------------------
Established (§2.3): ``att256`` head, 8 attention heads, input 100, i.e.
``100*256*2 + 256*8 = 53 248`` parameters (+5.2 % on 1,015,000).
Choice of this module, NOT checked against the release's ``fold_*.pt`` (their
content remains to be inspected, §10 point 4: 82 MB each, more than ABMIL
alone would weigh): gated attention (two 100->256 projections, one 256->8
projection, all without bias, which gives exactly 53,248), and mean of the 8
head outputs to get back to 100 dimensions. It is therefore not a reproduction
of the distributed weights; it is an operator of the same size.

THE THREE IMPLEMENTATION TRAPS (§7.4, copied)
---------------------------------------------
1. **``nn.Parameter(abmil(bags))`` detaches the computation graph.** The raw
   tensor must be assigned:
   ``G.nodes['gene/protein'].data['inp'] = abmil_output``. The faulty form is
   also the one that frozen injection requires, and the two variants differ
   only by a call that raises no error: its only effect is to make the
   attention inert.
2. **The ABMIL output must be recomputed at every iteration**, since
   ``backward()`` frees the graph.
3. **``abmil.parameters()`` must be added to the finetuning optimizer**, which
   today receives only ``self.model.parameters()``.

None of these three traps raises an error at run time (2 raises one only if the
output is reused; 1 and 3 never do): an arm E that suffers them runs for 31
hours and looks like arm D. They are guarded by
``tests/test_abmil_grad.py`` and ``tests/test_no_detach.py``.

The gradient reaches ABMIL only at finetuning (§7.3): pretraining reads the
features in blocks built by 4 child processes.
"""

from __future__ import annotations

import torch
from torch import nn

N_HEADS = 8
HIDDEN = 256
EXPECTED_N_PARAMS = 100 * HIDDEN * 2 + HIDDEN * N_HEADS  # 53 248, §2.3


class ABMIL(nn.Module):
    """Gated attention over irregular bags in the offsets/instances format.

    Why ``(instances, offsets)`` and not a dense tensor: no gene has all 207
    contexts and the bag size ranges from 1 to 181 (§2.1). A dense tensor
    (14782, 207, d) would be both huge and wrong (it would invent absent
    instances). The format is that of ``build_features.py`` (§7.5):
    ``offsets`` has ``n_bags + 1`` entries, cumulative bag sizes.
    """

    def __init__(self, dim: int = 100, hidden: int = HIDDEN, n_heads: int = N_HEADS):
        super().__init__()
        # No bias: that is what gives exactly 53,248 parameters (§2.3).
        self.V = nn.Linear(dim, hidden, bias=False)
        self.U = nn.Linear(dim, hidden, bias=False)
        self.w = nn.Linear(hidden, n_heads, bias=False)

    def forward(self, instances: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Returns one vector per bag, shape ``(n_bags, dim)``.

        Why a hand-written per-segment softmax: the softmax must normalise
        *within each bag*, not over all instances. Why
        ``m.detach()``: the softmax is translation-invariant, the maximum only
        serves numerical stability and must not carry a gradient.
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
        alpha = e / denom[seg]                              # (N, H), sums to 1 per bag and per head

        weighted = alpha[:, :, None] * instances[:, None, :]  # (N, H, D)
        out = torch.zeros(n_bags, h, instances.shape[1], dtype=a.dtype, device=a.device)
        out = out.index_add(0, seg, weighted)
        return out.mean(dim=1)                              # moyenne des tetes -> (n_sacs, D)
