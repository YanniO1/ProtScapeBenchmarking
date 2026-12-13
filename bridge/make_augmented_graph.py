"""Append ProtScape target features to the KG-Bench graph's x (gene rows only).

x_new = [x_old (9 cols) | protscape mean embedding (1536) | missing flag (1)]
Non-gene nodes get 0 in the appended columns. Everything else in the graph is untouched.
"""
import glob, os, sys, torch
ML = os.path.expanduser("~/ML")
src = glob.glob(f"{ML}/Benchmark_GNN_OpenTargets/results/*_graph.pt")[0]
g = torch.load(src, map_location="cpu", weights_only=False)
f = torch.load(f"{ML}/bridge/protscape_target_features.pt", weights_only=False)

idx, extra = f["node_index"], f["x"]
n_gene = g.metadata["node_info"]["Genes"]
assert len(idx) == n_gene == extra.shape[0]
# sanity: these rows must be the gene rows (gene one-hot = column 2 set)
assert (g.x[idx, 2] == 1).all(), "node_index rows are not gene nodes"
assert (g.x[:, 2].sum() == n_gene), "other nodes have gene one-hot set"

new = torch.zeros(g.x.shape[0], extra.shape[1])
new[idx] = extra
g.x = torch.cat([g.x.float(), new], dim=1)
g.metadata = dict(g.metadata); g.metadata["feature_columns"] = [g.x.shape[1]]
g.metadata["extra_features"] = "protscape_mean_pooled_1536+missing_flag (gene rows only)"
out = f"{ML}/bridge/graphs/protscape_graph.pt"
torch.save(g, out)
print("source:", os.path.basename(src)); print("x:", tuple(g.x.shape), "->", out)
print("gene rows with embedding:", int((new[idx][:, -1] == 0).sum()), "| missing:", int(new[idx][:, -1].sum()))
