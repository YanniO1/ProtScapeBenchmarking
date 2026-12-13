"""Build ProtScape Target-node features for the KG-Bench graph.

Ensembl ID (KG-Bench gene node) -> uppercase HGNC symbol -> mean over the protein's
context embeddings in protein_embeddings.pt. Targets ProtScape does not cover get a zero
vector and missing=1. Output rows are ordered by KG-Bench gene node index.
"""
import glob, pickle, sys, os
import numpy as np, pandas as pd, torch

ML = os.path.expanduser("~/ML")
REL = f"{ML}/protscape_release"
EMB = f"{REL}/embeddings/s2gae_att_k1_fixed_do04_uni5e6/protein_embeddings.pt"
OUT = f"{ML}/bridge"
sys.path.insert(0, f"{ML}/ProtScape")
from downstream_tasks.data.loaders import build_gene_means_from_hc

# 1. KG-Bench gene nodes (Ensembl -> global node index), ordered by index
maps = pickle.load(open(glob.glob(f"{ML}/Benchmark_GNN_OpenTargets/processed_data/mappings/all_mappings_*.pkl")[0], "rb"))
gkm = maps["gene_key_mapping"]
ensg = sorted(gkm, key=gkm.get)
node_idx = np.array([gkm[e] for e in ensg])
assert (np.diff(node_idx) == 1).all(), "gene nodes not contiguous"

# 2. Ensembl -> HGNC symbol, from the gene tables shipped with the ProtScape release
a = pd.read_csv(f"{REL}/data/raw/als_gene_metadata.csv").rename(columns={"gene_identifier": "ensembl_id"})
b = pd.read_csv(f"{REL}/data/raw/hbca_gene_metadata.csv")
tab = pd.concat([a, b]).dropna()
tab["ensembl_id"] = tab["ensembl_id"].str.split(".").str[0]
tab["gene_symbol"] = tab["gene_symbol"].astype(str).str.upper()
e2s = tab.drop_duplicates("ensembl_id").set_index("ensembl_id")["gene_symbol"].to_dict()
symbols = [e2s.get(e) for e in ensg]

# 3. mean-pool each protein's vectors across the contexts that contain it
emb = torch.load(EMB, map_location="cpu", weights_only=True, mmap=True)
print("keys:", list(emb.keys()) if isinstance(emb, dict) else type(emb))
n_ctx = len(emb["embeddings"]); first = next(iter(emb["embeddings"].values()))
d = first.shape[1]; print("contexts:", n_ctx, "| d =", d, "| dtype", first.dtype)
wanted = {s for s in symbols if s}
means, g2cells = build_gene_means_from_hc(emb, wanted)
del emb

# 4. assemble [n_genes, d+1]: embedding (zeros if absent) + missing flag
X = np.zeros((len(ensg), d + 1), dtype=np.float32)
rows = []
for i, (e, s) in enumerate(zip(ensg, symbols)):
    hit = s in means
    if hit: X[i, :d] = means[s]
    else:   X[i, d] = 1.0
    rows.append((e, s, hit, len(g2cells.get(s, [])) if hit else 0))
audit = pd.DataFrame(rows, columns=["ensembl_id", "hgnc_symbol", "in_protscape", "n_contexts"])
audit.insert(0, "node_index", node_idx)
audit.to_csv(f"{OUT}/target_feature_audit.csv", index=False)
torch.save({"x": torch.from_numpy(X), "node_index": torch.from_numpy(node_idx), "ensembl_id": ensg,
            "hgnc_symbol": symbols, "d": d, "layout": "[:d]=mean embedding, [d]=missing flag"},
           f"{OUT}/protscape_target_features.pt")

print(f"\nKG-Bench target nodes:        {len(ensg)}")
print(f"  with an HGNC symbol:        {sum(s is not None for s in symbols)}")
print(f"  found in ProtScape:         {audit.in_protscape.sum()}")
print(f"  zero vector, missing=1:     {(~audit.in_protscape).sum()}")
print("contexts per found protein: ", audit.loc[audit.in_protscape, 'n_contexts'].describe()[["min","50%","max"]].to_dict())
