"""Arm D: armB's gated ABMIL, but over the paper's cell-extended instances
[protein vector (1536) || context's cell embedding (1536)] = 3072-d (bags_cell.pt).

Only change vs armB: what is in each bag item. Same single head, no PDL, same 16-d
output, same joint training from KG-Bench's drug-disease loss. The two halves are
scaled by their own std (not one global std) so the cell half, which is the wider of
the two, cannot dominate the attention by scale alone.
"""
import os, torch, torch.nn as nn
from torch_geometric.utils import softmax as seg_softmax

ML = os.path.expanduser("~/ML"); B = f"{ML}/bridge"
_BAGS = None; _IDX = None

def bags():
    global _BAGS, _IDX
    if _BAGS is None:
        b = torch.load(f"{B}/graphs/bags_cell.pt")
        X = b["X"]; h = X.size(1) // 2
        X = torch.cat([X[:, :h] / X[:, :h].std(), X[:, h:] / X[:, h:].std()], 1)
        b["X"] = X; _BAGS = b
        _IDX = torch.load(f"{B}/protscape_target_features.pt", weights_only=False)["node_index"]
    return _BAGS, _IDX

class ContextAttention(nn.Module):
    def __init__(self, d=3072, h=32, out=16, n=1211):
        super().__init__()
        self.V = nn.Linear(d, h); self.U = nn.Linear(d, h); self.w = nn.Linear(h, 1)
        self.proj = nn.Linear(d, out)
        self.unk = nn.Parameter(torch.zeros(out)); self.n = n; self.last_attn = None
    def forward(self):
        b, _ = bags(); X, seg = b["X"], b["seg"]
        e = self.w(torch.tanh(self.V(X)) * torch.sigmoid(self.U(X))).squeeze(-1)
        a = seg_softmax(e, seg, num_nodes=self.n); self.last_attn = a.detach()
        pooled = torch.zeros(self.n, X.size(1)).index_add_(0, seg, a.unsqueeze(-1) * X)
        out = self.proj(pooled)
        empty = torch.bincount(seg, minlength=self.n) == 0
        return torch.where(empty.unsqueeze(-1), self.unk.expand_as(out), out)

def wrap(cls):
    class Wrapped(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self.pool = ContextAttention()
        def forward(self, x, edge_index, *r, **k):
            _, idx = bags(); x = x.clone(); x[idx, -16:] = self.pool()
            return super().forward(x, edge_index, *r, **k)
    Wrapped.__name__ = cls.__name__; return Wrapped
