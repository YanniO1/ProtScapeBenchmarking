"""ESM2-only control: same layout as the ProtScape graph, but the 1536-d ProtScape block is replaced by the
raw ESM2-3B (layer 33) 2560-d sequence embedding, looked up by the same uppercase HGNC symbol; zero + flag if absent."""
import glob, os, torch, numpy as np, pandas as pd
ML = os.path.expanduser("~/ML")
df = pd.read_pickle(f"{ML}/protscape_release/data/sequence_embeddings/gene_protein_embeddings_esm2_3B_layer33.plk")
print(df.shape, list(df.columns))
emb = {str(n).upper(): np.asarray(v, dtype=np.float32) for n, v in zip(df["gene_name"], df["ESM2-Embeddings"])}
d = len(next(iter(emb.values()))); print("ESM2 d =", d, "n =", len(emb))
audit = pd.read_csv(f"{ML}/bridge/target_feature_audit.csv")
f = torch.load(f"{ML}/bridge/protscape_target_features.pt", weights_only=False)
assert list(audit.node_index) == list(f["node_index"].tolist())
X = torch.zeros(len(audit), d + 1); found = 0
for i, s in enumerate(audit.hgnc_symbol.fillna("").astype(str).str.upper()):
    if s in emb: X[i, :d] = torch.from_numpy(emb[s]); found += 1
    else: X[i, d] = 1
print(f"found {found}/{len(audit)}; missing {len(audit)-found}; also in ProtScape: {int((audit.in_protscape & (X[:, d]==0).numpy()).sum())}")
g = torch.load(glob.glob(f"{ML}/Benchmark_GNN_OpenTargets/results/*_graph.pt")[0], map_location="cpu", weights_only=False)
idx = f["node_index"]; assert (g.x[idx, 2] == 1).all()
new = torch.zeros(g.x.shape[0], d + 1); new[idx] = X
g.x = torch.cat([g.x.float(), new], 1)
g.metadata = dict(g.metadata); g.metadata["feature_columns"] = [g.x.shape[1]]
g.metadata["extra_features"] = "esm2_3B_layer33_2560+missing_flag (gene rows only)"
torch.save(g, f"{ML}/bridge/graphs/esm2_graph.pt"); print("x:", tuple(g.x.shape))
