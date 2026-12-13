"""Disease-aware scorer: logit(p, d) = MLP([z_p ; W e_d]), no per-disease parameters.

z_p comes from the repo's gated ABMIL attention and pooling over the protein's
context bag (disease-agnostic), followed by LayerNorm + dropout as in
ABMIL_ContextOnly; or, for the ESM2 control, from the sequence vector alone.
"""

import torch
import torch.nn as nn

from ..models.abmil import pool_context_embeddings
from ..models.attention import get_attention_module


class ABMILEncoder(nn.Module):
    def __init__(self, ctx_dim, att_hidden=256, num_heads=8, dropout=0.4):
        super().__init__()
        self.num_heads = num_heads
        self.attention = get_attention_module("gated", ctx_dim, att_hidden, num_heads)
        self.norm = nn.LayerNorm(num_heads * ctx_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = num_heads * ctx_dim

    def forward(self, x, batch, ptr, return_attention=False):
        att = self.attention(x, batch=batch, ptr=ptr)
        z = self.dropout(self.norm(pool_context_embeddings(x, att, batch, ptr, self.num_heads)))
        return (z, att) if return_attention else z


class VectorEncoder(nn.Module):
    """ESM2 control: one fixed vector per protein, no context bag."""

    def __init__(self, dim, dropout=0.4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = dim

    def forward(self, x):
        return self.dropout(self.norm(x))


class PairScorer(nn.Module):
    def __init__(self, z_dim, e_dim, e_proj=256, hidden=256, dropout=0.4):
        super().__init__()
        self.W = nn.Linear(e_dim, e_proj)
        self.e_norm = nn.LayerNorm(e_proj)
        self.mlp = nn.Sequential(
            nn.Linear(z_dim + e_proj, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, z, e):
        return self.mlp(torch.cat([z, self.e_norm(self.W(e))], dim=1)).squeeze(1)
