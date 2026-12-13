"""Positive control: can a linear probe recover the paper's PD therapeutic-target labels
from the embeddings AS WE EXTRACTED THEM?

Reproduces the paper's two linear rows (ESM2 linear probe, mean-pool LR, and the
mean-pool+ESM2 concatenation) on MONDO_0005180, using the release's own 6-fold split:
fold_0 is the fixed test set, the other five rotate as validation (C chosen on val),
and we report mean test AUPRC over the five fold-specific models -- the paper's protocol.

Run twice: on every PD-labelled protein we have features for, and restricted to the
536 that are also KG-Bench Target nodes (the exact rows fed to the GNN).
"""
import os, sys, csv, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

ML = os.path.expanduser("~/ML"); REL = f"{ML}/protscape_release"
sys.path.insert(0, f"{ML}/ProtScape")
from downstream_tasks.data.loaders import build_gene_means_from_hc

TT = f"{REL}/data/downstream_tasks/therapeutic_target_dataset"
z = np.load(f"{TT}/splits/therapeutic_target_mondo_0005180.npz", allow_pickle=True)
genes = [str(g) for g in z["genes"]]; y_all = z["labels"].ravel().astype(int)
folds = [z[f"fold_{i}"] for i in range(6)]
print(f"split: {len(genes)} genes, {y_all.sum()} positives, folds {[len(f) for f in folds]}")

# --- features -----------------------------------------------------------------------
df = pd.read_pickle(f"{REL}/data/sequence_embeddings/gene_protein_embeddings_esm2_3B_layer33.plk")
esm = {str(n).upper(): np.asarray(v, dtype=np.float32) for n, v in zip(df["gene_name"], df["ESM2-Embeddings"])}
emb = torch.load(f"{REL}/embeddings/s2gae_att_k1_fixed_do04_uni5e6/protein_embeddings.pt",
                 map_location="cpu", weights_only=True, mmap=True)
means, g2cells = build_gene_means_from_hc(emb, set(genes)); del emb

keep = [i for i, g in enumerate(genes) if g in esm and g in means]
G = [genes[i] for i in keep]; y = y_all[keep]
pos_of = {g: i for i, g in enumerate(G)}
E = np.stack([esm[g] for g in G]); P = np.stack([means[g] for g in G])
print(f"with both ESM2 and ProtScape: {len(G)} genes, {y.sum()} positives")

kg = {r["hgnc_symbol"] for r in csv.DictReader(open(f"{ML}/bridge/target_feature_audit.csv")) if r["hgnc_symbol"]}
in_kg = np.array([g in kg for g in G])
print(f"also a KG-Bench Target node: {in_kg.sum()} genes, {y[in_kg].sum()} positives\n")

FEATS = {"ESM2 (2560)": E, "ProtScape mean (1536)": P, "mean + ESM2 (4096)": np.hstack([P, E])}
# fold indices refer to the ORIGINAL gene list -> remap to rows of G
fold_rows = [np.array([pos_of[genes[i]] for i in f if genes[i] in pos_of]) for f in folds]

def run(mask, title):
    rows = []
    for name, X in FEATS.items():
        aps, aucs = [], []
        test = np.intersect1d(fold_rows[0], np.where(mask)[0])
        for v in range(1, 6):
            val = np.intersect1d(fold_rows[v], np.where(mask)[0])
            tr = np.intersect1d(np.concatenate([fold_rows[k] for k in range(1, 6) if k != v]), np.where(mask)[0])
            sc = StandardScaler().fit(X[tr])
            best, bc = -1, 1.0
            for C in (0.001, 0.01, 0.1, 1.0):
                m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
                s = average_precision_score(y[val], m.predict_proba(sc.transform(X[val]))[:, 1])
                if s > best: best, bc = s, C
            m = LogisticRegression(C=bc, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            p = m.predict_proba(sc.transform(X[test]))[:, 1]
            aps.append(average_precision_score(y[test], p)); aucs.append(roc_auc_score(y[test], p))
        rows.append((name, 100*np.mean(aps), 100*np.std(aps), 100*np.mean(aucs)))
    print(f"== {title}  (test fold n={len(test)}, {int(y[test].sum())} positives)")
    print(f"{'features':24s} {'AUPRC':>14s} {'AUROC':>8s}")
    for n, a, s, u in rows: print(f"{n:24s} {a:7.1f} ± {s:4.1f} {u:8.1f}")
    print()

run(np.ones(len(G), bool), "ALL PD-labelled proteins")
run(in_kg, "restricted to KG-Bench Target nodes")
print("paper anchors (Ext. Data Table 4/5, mean test AUPRC %):")
print("  ESM2 linear probe, PD only ......... 72.4")
print("  ESM2 linear probe, mean of 15 dis .. 55.2")
print("  mean-pool LR,      mean of 15 dis .. 57.3")
print("  mean-pool+ESM2 LR, mean of 15 dis .. 65.9")
