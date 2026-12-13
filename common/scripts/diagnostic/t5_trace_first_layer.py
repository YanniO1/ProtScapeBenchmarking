"""Trace d'execution (CPU, lecture seule) : l'entree de la premiere couche est-elle G.nodes['gene/protein'].data['inp'] ?

Charge le VRAI modele sauvegarde (model.pt, node_embs.pt, weights_only=True), reconstruit les VRAIES couches
``HeteroRGCNLayer`` (le predicteur DistMult n'est pas necessaire : ``forward(..., return_h=True)`` rend ``h`` avant lui)
et appelle le VRAI ``HeteroRGCN.forward`` sur un petit sous-graphe echantillonne du kg1 (aretes reelles, ids reels).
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
# sous-graphe : jusqu'a 4000 aretes par relation (+ inverses, comme TxData : rev_<rel>, extremites echangees)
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
print(f"[{TAG}] sous-graphe : {G.num_nodes()} noeuds, {G.num_edges()} aretes, {len(G.canonical_etypes)} types d'aretes")
l1, l2 = HeteroRGCNLayer(100, 100, etypes), HeteroRGCNLayer(100, 100, etypes)
l1.load_state_dict({k[len('layer1.'):]: v for k, v in sd.items() if k.startswith("layer1.")})
l2.load_state_dict({k[len('layer2.'):]: v for k, v in sd.items() if k.startswith("layer2.")})
stub = types.SimpleNamespace(layer1=l1, layer2=l2, attention=False)
seen = {}
l1.register_forward_pre_hook(lambda m, a: seen.update(feat=a[1], G=a[0]))
with torch.no_grad():
    h = HeteroRGCN.forward(stub, G, None, return_h=True)
X = seen["feat"]["gene/protein"]; I = G.nodes["gene/protein"].data["inp"]
print(f"[{TAG}] entree de layer1 pour gene/protein : forme {tuple(X.shape)} | meme stockage que G.nodes['gene/protein'].data['inp'] : "
      f"{X.data_ptr() == I.data_ptr()} | torch.equal : {torch.equal(X, I)}")
print(f"[{TAG}] ecart-type {float(X.std()):.6f} | norme de Frobenius {float(X.norm()):.4f} | norme moyenne d'une ligne {float(X.norm(dim=1).mean()):.5f}")
mean = torch.from_numpy(np.load(f"{_CAGNN_ROOT}/features/mean.npy"))
print(f"[{TAG}] ecart-type mean.npy {float(mean.std()):.6f}")
# mecanique : le signal des genes atteint-il la sortie ? (PAS une mesure de performance)
def run(inp):
    G.nodes["gene/protein"].data["inp"] = inp
    with torch.no_grad(): return HeteroRGCN.forward(stub, G, None, return_h=True)
hs = h["gene/protein"].clone()
for name, alt in (("zeros", torch.zeros_like(I)), ("lignes melangees", I[torch.randperm(I.shape[0], generator=torch.Generator().manual_seed(0))]), ("x10", I * 10)):
    ha = run(alt)["gene/protein"]
    print(f"[{TAG}] sortie couche 2 des gene/protein, inp -> {name} : ||h' - h|| / ||h|| = {float((ha - hs).norm() / hs.norm()):.4f}")
# part du signal qui vient des genes ou des autres types : annuler les autres types
G.nodes["gene/protein"].data["inp"] = I
oth = {t: G.nodes[t].data["inp"].clone() for t in G.ntypes if t != "gene/protein"}
for t in oth: G.nodes[t].data["inp"] = torch.zeros_like(oth[t])
with torch.no_grad(): h0 = HeteroRGCN.forward(stub, G, None, return_h=True)
for t in oth: G.nodes[t].data["inp"] = oth[t]
print(f"[{TAG}] sortie des gene/protein si TOUS LES AUTRES TYPES ont inp=0 : ||h' - h|| / ||h|| = {float((h0['gene/protein'] - hs).norm() / hs.norm()):.4f}")
