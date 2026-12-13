"""Gated ABMIL head (att256, 8 heads) for ONE drug, and its "mean" control.

WHAT IS TAKEN FROM THE RELEASE AND WHAT IS NOT
------------------------------------------------
The release folder is called ``abmil_..._gated_8_..._att256_..._cw1`` and its ``model_config.csv`` gives
``num_heads=8, att_hidden_dim=256, dropout=0, classifier_type=linear``. What is kept: GATED attention
(``tanh(V x) * sigmoid(U x)`` -> 256, then ``w`` -> 8 heads), softmax over a bag's instances, a weighted sum per head,
a LINEAR classifier to one logit. The detail of the release's weights (normalisation, context projection) is NOT
reproduced: it is an operator of the same family, not the distributed weights (cf. ``CellAwareGNN/docs/abmil-options.md``).

HOW THE 8 HEADS ARE COMBINED: CONCATENATION
-----------------------------------------------
The 8 weighted vectors (one per head) are CONCATENATED (8*D) then fed to the linear classifier (8*D -> 1). The
release does the same (its linear classifier has an input of ``8 * 3072 + ...``). Unlike the head average
of arm D (``injection/abmil.py``), concatenation lets each head carry its own decision direction.

WHY THE COMPUTATION IS DONE WITHOUT MATERIALISING THE 8 VECTORS
-------------------------------------------------------------------
The classifier is LINEAR: ``logit = sum_h c_h . (sum_i a_ih x_i) + b = sum_i sum_h a_ih (c_h . x_i) + b``. The
scores ``s_ih = c_h . x_i`` (N x 8) are therefore computed first, then the weighted sum: same value, memory N*8 instead of N*8*D
(with D = 1536 and bags of several tens of thousands of instances, the difference decides whether it fits on the GPU).
``forward_explicit`` does the literal computation and serves as the tests' reference.

THE "MEAN" CONTROL IS THE SAME MODEL WITH ``a_ih = 1/n``
-------------------------------------------------------------
Same classifier (same size, same initialisation), same V/U/w created but unused: the only difference with
ABMIL is the weighting of the instances. That is what makes "ABMIL minus mean" measure the attention.

TRAP OF ARM D, GUARDED HERE: no ``detach`` between the attention and the logit (test_perdisease: the gradient reaches V, U, w).
"""

from __future__ import annotations

import torch
from torch import nn

N_HEADS = 8
HIDDEN = 256


def segment_softmax(a: torch.Tensor, seg: torch.Tensor, n_bags: int) -> torch.Tensor:
    """Softmax over the instances of each bag, per head. ``a``: (N, H); sums to 1 per (bag, head)."""
    h = a.shape[1]
    idx = seg[:, None].expand(-1, h)
    m = torch.zeros(n_bags, h, dtype=a.dtype, device=a.device)
    m = m.scatter_reduce(0, idx, a.detach(), reduce="amax", include_self=False)  # maximum : stabilite seulement
    e = torch.exp(a - m[seg])
    denom = torch.zeros_like(m).index_add(0, seg, e)
    return e / denom[seg]


class BagClassifier(nn.Module):
    def __init__(self, dim: int, hidden: int = HIDDEN, n_heads: int = N_HEADS, uniform: bool = False):
        super().__init__()
        self.uniform, self.n_heads, self.dim = uniform, n_heads, dim
        self.V = nn.Linear(dim, hidden, bias=False)
        self.U = nn.Linear(dim, hidden, bias=False)
        self.w = nn.Linear(hidden, n_heads, bias=False)
        self.classifier = nn.Linear(n_heads * dim, 1)

    @staticmethod
    def _seg(offsets: torch.Tensor, device) -> torch.Tensor:
        counts = offsets[1:] - offsets[:-1]
        return torch.repeat_interleave(torch.arange(counts.numel(), device=device), counts)

    def attention(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Weights ``alpha`` (N, H), sums to 1 per bag and per head."""
        seg = self._seg(offsets, x.device)
        n_bags = offsets.numel() - 1
        if self.uniform:
            counts = (offsets[1:] - offsets[:-1]).to(x.dtype)
            return (1.0 / counts[seg])[:, None].expand(-1, self.n_heads)
        gate = torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))
        return segment_softmax(self.w(gate), seg, n_bags)

    def forward(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """One logit per bag, shape ``(n_bags,)``."""
        seg = self._seg(offsets, x.device)
        alpha = self.attention(x, offsets)                                  # (N, H)
        c = self.classifier.weight.view(self.n_heads, self.dim)             # (H, D)
        s = x @ c.t()                                                       # (N, H) : c_h . x_i
        out = torch.zeros(offsets.numel() - 1, dtype=x.dtype, device=x.device).index_add(0, seg, (alpha * s).sum(1))
        return out + self.classifier.bias

    def forward_explicit(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Literal version (concatenated head vectors). Tests' reference; too memory-hungry for training."""
        seg = self._seg(offsets, x.device)
        alpha = self.attention(x, offsets)
        pooled = torch.zeros(offsets.numel() - 1, self.n_heads, self.dim, dtype=x.dtype, device=x.device)
        pooled = pooled.index_add(0, seg, alpha[:, :, None] * x[:, None, :])
        return self.classifier(pooled.flatten(1)).squeeze(1)
