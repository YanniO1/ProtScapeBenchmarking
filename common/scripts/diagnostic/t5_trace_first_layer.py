"""Execution trace (CPU, read-only): is the input of the first layer G.nodes['gene/protein'].data['inp']?

Loads the REAL saved model (model.pt, node_embs.pt, weights_only=True), rebuilds the REAL ``HeteroRGCNLayer``
layers (the DistMult predictor is not needed: ``forward(..., return_h=True)`` returns ``h`` before it)
and calls the REAL ``HeteroRGCN.forward`` on a small sampled subgraph of kg1 (real edges, real ids).
"""
import sys, types, numpy as np, pandas as pd, torch, dgl
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)
sys.path.insert(0, f"{_CAGNN_ROOT}/CellAwareGNN")
from txgnn.model import HeteroRGCN, HeteroRGCNLayer

RUN = sys.argv[1]; TAG = sys.argv[2]
kg = f"{_CAGNN_ROOT}/kg1"
rng = np.random.default_rng(0)
df = pd.read_csv(f"{kg}/kg_directed.csv", dtype=str, usecols=["x_type", "x_id", "relation", "y_type", "y_id", "x_idx", "y_idx"])
df["x_idx"] = df.x_idx.astype(float).astype(int); df["y_idx"] = df.y_idx.astype(float).astype(int)
nn_ = {}
for s in ("x", "y"):
    for t, m in df.groupby(f"{s}_type")[f"{s}_idx"].max().items(): nn_[t] = max(nn_.get(t, 0), int(m) + 1)
sd = torch.load(f"{RUN}/model.pt", map_location="cpu", weights_only=True)
embs = torch.load(f"{RUN}/node_embs.pt", map_location="cpu", weights_only=True)
etypes = sorted({k.split(".")[2] for k in sd if k.startswith("layer1.weight")})
# subgraph: up to 4000 edges per relation (+ inverses, as in TxData: rev_<rel>, ends swapped)
data = {}
for rel, g in df.groupby("relation"):
    g = g.sample(n=min(4000, len(g)), random_state=0)
    xt, yt = g.x_type.iloc[0], g.y_type.iloc[0]
    data[(xt, rel, yt)] = (torch.tensor(g.x_idx.values), torch.tensor(g.y_idx.values))
    if f"rev_{rel}" in etypes:
        data[(yt, f"rev_{rel}", xt)] = (torch.tensor(g.y_idx.values), torch.tensor(g.x_idx.values))
G = dgl.heterograph(data, num_nodes_dict=nn_)
assert set(G.etypes) <= set(etypes), set(G.etypes) - set(etypes)
for t in G.ntypes: G.nodes[t].data["inp"] = embs[t].detach().float().clone()
print(f"[{TAG}] subgraph: {G.num_nodes()} nodes, {G.num_edges()} edges, {len(G.canonical_etypes)} edge types")
l1, l2 = HeteroRGCNLayer(100, 100, etypes), HeteroRGCNLayer(100, 100, etypes)
l1.load_state_dict({k[len('layer1.'):]: v for k, v in sd.items() if k.startswith("layer1.")})
l2.load_state_dict({k[len('layer2.'):]: v for k, v in sd.items() if k.startswith("layer2.")})
stub = types.SimpleNamespace(layer1=l1, layer2=l2, attention=False)
seen = {}
l1.register_forward_pre_hook(lambda m, a: seen.update(feat=a[1], G=a[0]))
with torch.no_grad():
    h = HeteroRGCN.forward(stub, G, None, return_h=True)
X = seen["feat"]["gene/protein"]; I = G.nodes["gene/protein"].data["inp"]
print(f"[{TAG}] input of layer1 for gene/protein: shape {tuple(X.shape)} | same storage as G.nodes['gene/protein'].data['inp']: "
      f"{X.data_ptr() == I.data_ptr()} | torch.equal : {torch.equal(X, I)}")
print(f"[{TAG}] ecart-type {float(X.std()):.6f} | norme de Frobenius {float(X.norm()):.4f} | norme moyenne d'une ligne {float(X.norm(dim=1).mean()):.5f}")
mean = torch.from_numpy(np.load(f"{_CAGNN_ROOT}/features/mean.npy"))
print(f"[{TAG}] ecart-type mean.npy {float(mean.std()):.6f}")
# mechanics: does the genes' signal reach the output? (NOT a performance measure)
def run(inp):
    G.nodes["gene/protein"].data["inp"] = inp
    with torch.no_grad(): return HeteroRGCN.forward(stub, G, None, return_h=True)
hs = h["gene/protein"].clone()
for name, alt in (("zeros", torch.zeros_like(I)), ("lignes melangees", I[torch.randperm(I.shape[0], generator=torch.Generator().manual_seed(0))]), ("x10", I * 10)):
    ha = run(alt)["gene/protein"]
    print(f"[{TAG}] sortie couche 2 des gene/protein, inp -> {name} : ||h' - h|| / ||h|| = {float((ha - hs).norm() / hs.norm()):.4f}")
# share of the signal that comes from the genes or from the other types: zero out the other types
G.nodes["gene/protein"].data["inp"] = I
oth = {t: G.nodes[t].data["inp"].clone() for t in G.ntypes if t != "gene/protein"}
for t in oth: G.nodes[t].data["inp"] = torch.zeros_like(oth[t])
with torch.no_grad(): h0 = HeteroRGCN.forward(stub, G, None, return_h=True)
for t in oth: G.nodes[t].data["inp"] = oth[t]
print(f"[{TAG}] output of gene/protein if ALL OTHER TYPES have inp=0: ||h' - h|| / ||h|| = {float((h0['gene/protein'] - hs).norm() / hs.norm()):.4f}")
