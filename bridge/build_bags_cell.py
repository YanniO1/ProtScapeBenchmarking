"""Bags with the paper's cell-extended instances: each bag item is
[protein vector in context c (1536) || cell embedding of context c (1536)] = 3072-d,
matching ProtScape's `abmil_hc_cell_ext_embed_*` downstream readout.

Reuses graphs/bags.pt (built in KG-Bench gene-node order) and appends the per-context
vector from the release's cell_embeddings.pt. Saves graphs/bags_cell.pt with the same
keys as bags.pt so armD can drop in where armB used bags.pt.
"""
import os, torch

ML = os.path.expanduser("~/ML"); B = f"{ML}/bridge"
REL = f"{ML}/protscape_release/embeddings/s2gae_att_k1_fixed_do04_uni5e6"

b = torch.load(f"{B}/graphs/bags.pt", map_location="cpu")
X, seg, ctx, n = b["X"], b["seg"], b["ctx"], b["n"]
ce = torch.load(f"{REL}/cell_embeddings.pt", map_location="cpu", weights_only=True)
C, cell_ids = ce["embeddings"].float(), ce["cell_ids"]

# context id -> row of the cell-embedding matrix
pos = {int(c): i for i, c in enumerate(cell_ids)}
missing = sorted({int(c) for c in ctx.tolist()} - pos.keys())
assert not missing, f"context ids absent from cell_embeddings.pt: {missing[:10]}"
rows = torch.tensor([pos[int(c)] for c in ctx.tolist()])

Xc = torch.cat([X, C[rows]], dim=1)
std = float(Xc.std())
print("X", tuple(X.shape), "+ cell", tuple(C.shape), "->", tuple(Xc.shape),
      "| contexts used", len(set(ctx.tolist())), "| std", round(std, 4),
      "| protein-half std", round(float(X.std()), 4), "| cell-half std", round(float(C[rows].std()), 4))

torch.save({"X": Xc, "seg": seg, "ctx": ctx, "n": n, "std": std}, f"{B}/graphs/bags_cell.pt")
print("saved", f"{B}/graphs/bags_cell.pt")
