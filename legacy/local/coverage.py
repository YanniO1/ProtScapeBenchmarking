"""Coverage check: can ProtScape embeddings cover PrimeKG's drug-indication task?

Answers three questions that decide whether the CellAwareGNN plan is viable:
  1. how many PrimeKG drugs have >=1 target protein present in ProtScape
  2. how many PrimeKG diseases have >=1 associated protein present in ProtScape
  3. how many of the ~9,388 unique indication edges have BOTH sides covered

Join key is the HGNC gene symbol: ProtScape's protein_names vs PrimeKG's
x_name/y_name on gene/protein nodes. Symbols are uppercased on both sides,
matching downstream_tasks/data/loaders.py:226.

Reads the 6.5 GB tensor with mmap so only the name lists land in RAM.

Usage:  python -I coverage.py
"""

import csv
import os
import pickle
import statistics
from collections import Counter, defaultdict

import torch
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

EMB_DIR = f"{_BASE}/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6"
EMB = os.path.join(EMB_DIR, "protein_embeddings.pt")
KG = f"{_BASE}/primekg/kg.csv"
OUT_DIR = f"{_BASE}/coverage"
OUT = os.path.join(OUT_DIR, "coverage.pkl")


def pct(a, b):
    return f"{100.0 * a / b:5.1f}%" if b else "  n/a"


def summarize(counts, label):
    if not counts:
        print(f"  {label}: empty")
        return
    v = sorted(counts)
    print(f"  {label}: n={len(v):,}  mean={statistics.mean(v):.1f}  "
          f"median={statistics.median(v)}  min={v[0]}  max={v[-1]}")


# ---------------------------------------------------------------- ProtScape
def load_protscape():
    print("=" * 72)
    print("PROTSCAPE")
    print("=" * 72)

    try:
        d = torch.load(EMB, map_location="cpu", weights_only=True, mmap=True)
        print("loaded with mmap=True (tensors stay on disk)")
    except Exception as exc:
        print(f"mmap failed ({type(exc).__name__}: {exc}); loading fully")
        d = torch.load(EMB, map_location="cpu", weights_only=True)

    print(f"top-level keys: {sorted(d.keys())}")
    print(f"dataset_mode={d.get('dataset_mode')!r}  model_type={d.get('model_type')!r}  "
          f"checkpoint_epoch={d.get('checkpoint_epoch')!r}")

    embs = d["embeddings"]
    names = d["protein_names"]
    print(f"contexts in 'embeddings': {len(embs)}")

    gene_ctx = Counter()   # gene symbol -> number of cell contexts it appears in
    dim = None
    skipped = 0

    for cell_id, t in embs.items():
        nm = names.get(cell_id)
        if nm is None:
            nm = names.get(str(cell_id))
        if nm is None:
            skipped += 1
            continue
        if dim is None and hasattr(t, "shape") and len(t.shape) == 2:
            dim = int(t.shape[1])
        n = min(int(t.shape[0]), len(nm))
        for i in range(n):
            gene_ctx[str(nm[i]).upper()] += 1

    if skipped:
        print(f"WARNING: {skipped} contexts had no protein_names entry")

    print(f"embedding dim: {dim}")
    print(f"distinct gene symbols: {len(gene_ctx):,}")
    summarize(list(gene_ctx.values()), "contexts per gene")

    return set(gene_ctx), gene_ctx, dim


# ------------------------------------------------------------------ PrimeKG
def load_primekg():
    print()
    print("=" * 72)
    print("PRIMEKG")
    print("=" * 72)

    drug_targets = defaultdict(set)      # DrugBank id -> {gene symbol}
    disease_prots = defaultdict(set)     # (source, id) -> {gene symbol}
    disease_name = {}
    indications = set()                  # {(drug id, (source, disease id))}
    kg_symbols = set()

    csv.field_size_limit(10 ** 7)
    with open(KG, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = row["relation"]
            xt, yt = row["x_type"], row["y_type"]

            if xt == "gene/protein":
                kg_symbols.add(row["x_name"].upper())
            if yt == "gene/protein":
                kg_symbols.add(row["y_name"].upper())

            if rel == "drug_protein":
                # edges are stored in both directions
                if xt == "drug" and yt == "gene/protein":
                    drug_targets[row["x_id"]].add(row["y_name"].upper())
                elif yt == "drug" and xt == "gene/protein":
                    drug_targets[row["y_id"]].add(row["x_name"].upper())

            elif rel == "disease_protein":
                if xt == "disease" and yt == "gene/protein":
                    key = (row["x_source"], row["x_id"])
                    disease_prots[key].add(row["y_name"].upper())
                    disease_name[key] = row["x_name"]
                elif yt == "disease" and xt == "gene/protein":
                    key = (row["y_source"], row["y_id"])
                    disease_prots[key].add(row["x_name"].upper())
                    disease_name[key] = row["y_name"]

            elif rel == "indication":
                if xt == "drug" and yt == "disease":
                    key = (row["y_source"], row["y_id"])
                    indications.add((row["x_id"], key))
                    disease_name.setdefault(key, row["y_name"])
                elif yt == "drug" and xt == "disease":
                    key = (row["x_source"], row["x_id"])
                    indications.add((row["y_id"], key))
                    disease_name.setdefault(key, row["x_name"])

    print(f"distinct gene symbols in KG:        {len(kg_symbols):,}")
    print(f"drugs with >=1 target:              {len(drug_targets):,}")
    print(f"diseases with >=1 protein:          {len(disease_prots):,}")
    print(f"unique indication pairs:            {len(indications):,}")
    summarize([len(v) for v in drug_targets.values()], "targets per drug")
    summarize([len(v) for v in disease_prots.values()], "proteins per disease")

    return drug_targets, disease_prots, disease_name, indications, kg_symbols


# ----------------------------------------------------------------- coverage
def report(ps_genes, gene_ctx, dim, drug_targets, disease_prots,
           disease_name, indications, kg_symbols):
    print()
    print("=" * 72)
    print("COVERAGE")
    print("=" * 72)

    shared = kg_symbols & ps_genes
    print(f"symbol overlap KG & ProtScape:      {len(shared):,} "
          f"({pct(len(shared), len(kg_symbols))} of KG symbols)")
    print(f"KG symbols absent from ProtScape:   {len(kg_symbols - ps_genes):,}")
    print(f"ProtScape genes absent from KG:     {len(ps_genes - kg_symbols):,}")

    cov_drugs = {d for d, g in drug_targets.items() if g & ps_genes}
    cov_dis = {k for k, g in disease_prots.items() if g & ps_genes}

    print()
    print(f"drugs with >=1 covered target:      {len(cov_drugs):,} / "
          f"{len(drug_targets):,}  ({pct(len(cov_drugs), len(drug_targets))})")
    print(f"diseases with >=1 covered protein:  {len(cov_dis):,} / "
          f"{len(disease_prots):,}  ({pct(len(cov_dis), len(disease_prots))})")

    # split by disease id source, since PrimeKG stores MONDO and MONDO_grouped
    by_src = Counter(src for src, _ in disease_prots)
    by_src_cov = Counter(src for src, _ in cov_dis)
    print("\n  by disease id source:")
    for src in sorted(by_src):
        print(f"    {src:<16} {by_src_cov[src]:>6,} / {by_src[src]:>6,}  "
              f"({pct(by_src_cov[src], by_src[src])})")

    print()
    print("bag sizes, restricted to covered proteins:")
    summarize([len(g & ps_genes) for g in drug_targets.values() if g & ps_genes],
              "covered targets per drug")
    summarize([len(g & ps_genes) for g in disease_prots.values() if g & ps_genes],
              "covered proteins per disease")

    # ---- the number that decides the project
    drug_ok = sum(1 for d, _ in indications if d in cov_drugs)
    dis_ok = sum(1 for _, k in indications if k in cov_dis)
    both = sum(1 for d, k in indications if d in cov_drugs and k in cov_dis)

    print()
    print("-" * 72)
    print("USABLE INDICATION EDGES")
    print("-" * 72)
    print(f"total unique indication pairs:      {len(indications):,}")
    print(f"  drug side covered:                {drug_ok:,}  ({pct(drug_ok, len(indications))})")
    print(f"  disease side covered:             {dis_ok:,}  ({pct(dis_ok, len(indications))})")
    print(f"  BOTH sides covered:               {both:,}  ({pct(both, len(indications))})")

    ind_src = Counter(k[0] for _, k in indications)
    ind_src_both = Counter(k[0] for d, k in indications
                           if d in cov_drugs and k in cov_dis)
    print("\n  by disease id source:")
    for src in sorted(ind_src):
        print(f"    {src:<16} {ind_src_both[src]:>6,} / {ind_src[src]:>6,}  "
              f"({pct(ind_src_both[src], ind_src[src])})")

    # ---- sanity check on Parkinson, the task we already have weights for
    print()
    print("-" * 72)
    print("SANITY CHECK: Parkinson (MONDO_0005180 -> PrimeKG id '5180')")
    print("-" * 72)
    hits = [k for k in disease_prots if k[1] == "5180" or "5180" in k[1].split("_")]
    if not hits:
        print("  no disease_protein edges found for id 5180")
    for k in hits:
        g = disease_prots[k]
        print(f"  {k}  {disease_name.get(k, '?')!r}")
        print(f"    proteins: {len(g):,}   covered by ProtScape: {len(g & ps_genes):,} "
              f"({pct(len(g & ps_genes), len(g))})")
        drugs = [d for d, kk in indications if kk == k]
        print(f"    indications: {len(drugs)}   with covered targets: "
              f"{sum(1 for d in drugs if d in cov_drugs)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump({
            "protscape_genes": ps_genes,
            "gene_context_counts": dict(gene_ctx),
            "embedding_dim": dim,
            "drug_targets": {d: sorted(g) for d, g in drug_targets.items()},
            "disease_proteins": {k: sorted(g) for k, g in disease_prots.items()},
            "disease_names": disease_name,
            "indications": sorted(indications),
            "covered_drugs": sorted(cov_drugs),
            "covered_diseases": sorted(cov_dis),
        }, f)
    print(f"\ncache written to {OUT}")
    print("Later scripts can read it instead of re-parsing the 1 GB CSV.")


if __name__ == "__main__":
    ps_genes, gene_ctx, dim = load_protscape()
    dt, dp, dn, ind, kgs = load_primekg()
    report(ps_genes, gene_ctx, dim, dt, dp, dn, ind, kgs)
    print("\ndone.")
